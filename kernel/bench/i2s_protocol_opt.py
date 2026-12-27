#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Additive whole-word I2_S bit-plane Hamming optimization & host benchmark.

Accelerates the shared goldend-osai-omega/1 I2_S signature distance kernel used by:
  - kernel/engines/fetch_adapter.py (JuniorFetchIndexer.search)
  - ports/brain/memsys_palace.py (MemoryPalace recall / bit-drift)

Design invariants:
  - Python stays reference (fetch_adapter.i2s_hamming and brain.gaia_bus.junior_absmean
    are imported untouched; junior_absmean is never renamed or altered).
  - c_kernel_owner remains "goldend" (Home is not a Linux kernel tree; Land/Sea are not C kernels).
  - No SVD, no fake multipliers, no M4 claims, watts_measured=False, model_pull=False.
  - Pure Python stdlib; zero network, zero disk writes.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    PROTOCOL,
    RATE,
    canonical_close,
    junior_absmean,
)

GENESIS = "0" * 16
from kernel.engines.fetch_adapter import (  # noqa: E402
    i2s_hamming as reference_i2s_hamming,
    text_to_i2s_hex,
)

_HAS_BIT_COUNT = hasattr(int, "bit_count")


def i2s_hamming_word(hex_a: str, hex_b: str) -> int:
    """Whole-word C-level big-int XOR + bit_count() Hamming distance over I2_S hex.

    Bit-for-bit identical to kernel.engines.fetch_adapter.i2s_hamming(hex_a, hex_b),
    replacing the per-byte Python loop with a single int.from_bytes XOR + bit_count().
    """
    ba = bytes.fromhex(hex_a)
    bb = bytes.fromhex(hex_b)
    la = len(ba)
    lb = len(bb)
    n = la if la < lb else lb
    if n == 0:
        return abs(la - lb) * 8
    x = int.from_bytes(ba[:n], "big") ^ int.from_bytes(bb[:n], "big")
    diff = x.bit_count() if _HAS_BIT_COUNT else bin(x).count("1")
    return diff + abs(la - lb) * 8


def i2s_hamming_batch(query_hex: str, candidate_hexes: Sequence[str]) -> List[int]:
    """Pre-decode query I2_S signature once and score all candidates in whole-word ops.

    Exact parity with [reference_i2s_hamming(query_hex, c) for c in candidate_hexes].
    """
    qa = bytes.fromhex(query_hex)
    lq = len(qa)
    q_int = int.from_bytes(qa, "big") if lq else 0
    out: List[int] = []
    for cand in candidate_hexes:
        cb = bytes.fromhex(cand)
        lc = len(cb)
        if lc == lq:
            if lq == 0:
                out.append(0)
                continue
            x = q_int ^ int.from_bytes(cb, "big")
            out.append(x.bit_count() if _HAS_BIT_COUNT else bin(x).count("1"))
        else:
            n = lq if lq < lc else lc
            if n == 0:
                out.append(abs(lq - lc) * 8)
                continue
            x = int.from_bytes(qa[:n], "big") ^ int.from_bytes(cb[:n], "big")
            diff = x.bit_count() if _HAS_BIT_COUNT else bin(x).count("1")
            out.append(diff + abs(lq - lc) * 8)
    return out


def verify_parity() -> Dict[str, Any]:
    """Verify exact bit-for-bit parity against reference fetch_adapter.i2s_hamming."""
    edge_pairs = [
        ("", ""),
        ("", "00"),
        ("ff", ""),
        ("00", "00"),
        ("ff", "00"),
        ("55aa", "aa55"),
        ("0123456789abcdef", "0123456789abcdef"),
        ("0123456789abcdef", "fedcba9876543210"),
        ("0123456789abcdef", "01234567"),
        ("0123", "0123456789abcdef"),
    ]
    corpus = [
        text_to_i2s_hex(f"goldend-osai-omega/1 i2s parity sample {i} memsys juniorfetch tritpack")
        for i in range(16)
    ]
    pairs = list(edge_pairs)
    for i in range(len(corpus)):
        pairs.append((corpus[i], corpus[(i * 5 + 3) % len(corpus)]))
        pairs.append((corpus[i], corpus[i]))

    mismatches = 0
    max_dev = 0.0
    for ha, hb in pairs:
        ref = reference_i2s_hamming(ha, hb)
        opt = i2s_hamming_word(ha, hb)
        if ref != opt:
            mismatches += 1
            max_dev = max(max_dev, float(abs(ref - opt)))

    q = corpus[0]
    batch_ref = [reference_i2s_hamming(q, c) for c in corpus]
    batch_opt = i2s_hamming_batch(q, corpus)
    if batch_ref != batch_opt:
        for r_val, o_val in zip(batch_ref, batch_opt):
            if r_val != o_val:
                mismatches += 1
                max_dev = max(max_dev, float(abs(r_val - o_val)))

    # Confirm junior_absmean reference remains callable and untouched
    abs_probe = junior_absmean([0.2, -0.4, 0.8, 0.0, -0.1, 0.6, -0.9, 0.3])
    abs_ok = abs_probe.get("protocol") == PROTOCOL and abs_probe.get("n") == 8 and len(abs_probe.get("i2s_hex", "")) == 4

    return {
        "ok": mismatches == 0 and abs_ok,
        "pairs_checked": len(pairs),
        "batch_checked": len(corpus),
        "mismatches": mismatches,
        "max_dev": max_dev,
        "junior_absmean_reference_ok": abs_ok,
        "reference_impl": "python:kernel.engines.fetch_adapter.i2s_hamming",
        "optimized_impl": "python:kernel.bench.i2s_protocol_opt.i2s_hamming_word",
    }


def run_host_benchmark(iterations: int = 20000, batch_size: int = 256, batch_rounds: int = 80) -> Dict[str, Any]:
    """Measure exact before/after wall-clock performance on this host (watts_measured=False)."""
    parity = verify_parity()
    a = text_to_i2s_hex("goldend-osai-omega/1 memsys palace fieldcore topological recall")
    b = text_to_i2s_hex("JuniorFetch offline rag winsor-p95 junior_absmean i2s hamming")
    candidates = [
        text_to_i2s_hex(f"juniorhome document chunk {i} tritpack memsys fetch protocol")
        for i in range(batch_size)
    ]

    # Pairwise benchmark (64-byte / 256-trit I2_S signatures)
    t0 = time.perf_counter()
    for _ in range(iterations):
        reference_i2s_hamming(a, b)
    t1 = time.perf_counter()
    for _ in range(iterations):
        i2s_hamming_word(a, b)
    t2 = time.perf_counter()

    ref_pair_ms = (t1 - t0) * 1000.0
    opt_pair_ms = (t2 - t1) * 1000.0
    pair_ratio = (ref_pair_ms / opt_pair_ms) if opt_pair_ms > 0.0 else 0.0

    # Batch search benchmark (1 query vs batch_size candidates, repeated batch_rounds)
    t3 = time.perf_counter()
    for _ in range(batch_rounds):
        [reference_i2s_hamming(a, c) for c in candidates]
    t4 = time.perf_counter()
    for _ in range(batch_rounds):
        i2s_hamming_batch(a, candidates)
    t5 = time.perf_counter()

    ref_batch_ms = (t4 - t3) * 1000.0
    opt_batch_ms = (t5 - t4) * 1000.0
    batch_ratio = (ref_batch_ms / opt_batch_ms) if opt_batch_ms > 0.0 else 0.0

    note = (
        f"i2s_protocol_opt host={platform.machine()} "
        f"mismatches={parity['mismatches']} pair_ratio={pair_ratio:.2f}x "
        f"batch_ratio={batch_ratio:.2f}x watts_measured=false"
    )
    close = canonical_close(GENESIS, a[:16], note)

    return {
        "ok": parity["ok"],
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND_HOST,
        "model_pull": False,
        "watts_measured": False,
        "m4_claimed": False,
        "svd": False,
        "c_kernel_owner": "goldend",
        "home_is_linux_kernel_tree": False,
        "host": {
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
        },
        "parity": parity,
        "pairwise": {
            "signature_bytes": len(bytes.fromhex(a)),
            "signature_trits": len(bytes.fromhex(a)) * 4,
            "iterations": iterations,
            "reference_ms": round(ref_pair_ms, 3),
            "optimized_ms": round(opt_pair_ms, 3),
            "reference_ops_per_sec": round(iterations / (t1 - t0), 1) if (t1 - t0) > 0 else 0.0,
            "optimized_ops_per_sec": round(iterations / (t2 - t1), 1) if (t2 - t1) > 0 else 0.0,
            "measured_ratio": round(pair_ratio, 2),
        },
        "batch": {
            "batch_size": batch_size,
            "rounds": batch_rounds,
            "total_comparisons": batch_size * batch_rounds,
            "reference_ms": round(ref_batch_ms, 3),
            "optimized_ms": round(opt_batch_ms, 3),
            "measured_ratio": round(batch_ratio, 2),
        },
        "note": note,
        "close": close,
    }


def selftest() -> Dict[str, Any]:
    parity = verify_parity()
    assert parity["ok"] and parity["mismatches"] == 0 and parity["max_dev"] == 0.0, parity
    note = f"i2s_protocol_opt selftest pairs={parity['pairs_checked']} batch={parity['batch_checked']} mismatches=0"
    close = canonical_close(GENESIS, "00" * 8, note)
    return {
        "protocol": PROTOCOL,
        "rate": RATE,
        "selftest": "PASS",
        "watts_measured": False,
        "m4_claimed": False,
        "c_kernel_owner": "goldend",
        "parity": parity,
        "note": note,
        "close": close,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="I2_S whole-word Hamming parity & host benchmark")
    parser.add_argument("--selftest", action="store_true", help="Run exact parity selftest")
    parser.add_argument("--bench", action="store_true", help="Run host-measured before/after benchmark")
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--batch-rounds", type=int, default=80)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.bench:
        res = run_host_benchmark(
            iterations=args.iterations,
            batch_size=args.batch_size,
            batch_rounds=args.batch_rounds,
        )
    else:
        res = selftest()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok", res.get("selftest") == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
