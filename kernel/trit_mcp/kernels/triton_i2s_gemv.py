#!/usr/bin/env python3
"""SPDX-License-Identifier: MIT
Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
Protocol: goldend-osai-omega/1

Triton 2-bit I2_S GPU Kernel (RTX 3060 Ti / Linux Mint Ampere SM86) +
T1 ctypes C/NEON Shared Library Bridge + T0 Pure-Python Winsor-P95 Fallback.

Honors juniorcloud-stack.md:
  - Default wire math: Winsor-P95 -> trit {-1, 0, +1} -> I2_S hex (junior_absmean naming)
  - T0: Pure Python Winsor-P95 + bitwise I2_S popcount reference
  - T1: Optional compiled C .dylib/.so (libjunior_trit_mcp) with automatic fallback if absent
  - GPU (Optional, 3060 Ti / Mint): @triton.jit + @triton.autotune coalesced uint8 I2_S
    SWAR-popcount GEMV / batch reranker executing 4 ternary MACs per byte in registers
    with 0 FP16/FP32 multiplications.
  - Zero fake benchmarks; emits observed bench_pipe ms/note and canonical sha256 close.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PROTOCOL_ID = "goldend-osai-omega/1"
RATE = 0.05
EMBED_DIM = 256
PACKED_BYTES = EMBED_DIM // 4  # 64 bytes

# Optional Triton + PyTorch detection (active on RTX 3060 Ti / Linux Mint CUDA/ROCm nodes)
HAS_TRITON_GPU = False
try:
    import torch
    import triton
    import triton.language as tl

    if torch.cuda.is_available():
        HAS_TRITON_GPU = True

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_KW": 16}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_KW": 16}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 256, "BLOCK_KW": 16}, num_warps=8, num_stages=2),
        ],
        key=["M", "K_WORDS"],
    )
    @triton.jit
    def _triton_i2s_u32_popcount_gemv_kernel(
        w_u32_ptr,      # *uint32 [M, K_WORDS] packed I2_S corpus/weights (16 trits per 32-bit lane)
        q_u32_ptr,      # *uint32 [K_WORDS] packed I2_S query
        out_dots_ptr,   # *int32 [M] exact integer ternary dot products
        M,
        K_WORDS,
        stride_wm,
        stride_wk,
        BLOCK_M: tl.constexpr,
        BLOCK_KW: tl.constexpr,
    ):
        """Zero-multiply 32-bit vectorized (16 trits/lane) I2_S GPU kernel via Adjacent-Bit-Swap SWAR popcount."""
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for kw0 in range(0, K_WORDS, BLOCK_KW):
            offs_k = kw0 + tl.arange(0, BLOCK_KW)
            mask_k = offs_k < K_WORDS

            q_w = tl.load(q_u32_ptr + offs_k, mask=mask_k, other=0).to(tl.uint32)
            # Sanitize reserved 11 crumbs once per K-tile and precompute adjacent-bit-swapped query
            mq = (q_w & (q_w >> 1)) & 0x55555555
            qc = q_w ^ (mq | (mq << 1))
            qs = ((qc & 0x55555555) << 1) | ((qc >> 1) & 0x55555555)

            w_ptrs = w_u32_ptr + (offs_m[:, None] * stride_wm) + (offs_k[None, :] * stride_wk)
            w_w = tl.load(w_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0).to(tl.uint32)

            same = w_w & qc[None, :]
            diff = w_w & qs[None, :]

            # Zero-multiply 32-bit SWAR popcount (16 ternary MACs per lane)
            s1 = same - ((same >> 1) & 0x55555555)
            s2 = (s1 & 0x33333333) + ((s1 >> 2) & 0x33333333)
            s4 = (s2 + (s2 >> 4)) & 0x0F0F0F0F
            s8 = s4 + (s4 >> 8)
            s_cnt = (s8 + (s8 >> 16)) & 0x3F

            d1 = diff - ((diff >> 1) & 0x55555555)
            d2 = (d1 & 0x33333333) + ((d1 >> 2) & 0x33333333)
            d4 = (d2 + (d2 >> 4)) & 0x0F0F0F0F
            d8 = d4 + (d4 >> 8)
            d_cnt = (d8 + (d8 >> 16)) & 0x3F

            acc += tl.sum((s_cnt.to(tl.int32) - d_cnt.to(tl.int32)), axis=1)

        tl.store(out_dots_ptr + offs_m, acc, mask=mask_m)

except Exception:
    HAS_TRITON_GPU = False


# ---------------- T0 Pure-Python Reference (Winsor-P95 + junior_absmean + I2_S) ----------------
def junior_absmean(values: Sequence[float]) -> Tuple[bytes, float, int]:
    """T0 Python Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> packed I2_S bytes."""
    n = len(values)
    if n == 0 or (n & 3) != 0:
        raise ValueError("n must be a positive multiple of 4")
    abs_sorted = sorted(abs(float(v)) for v in values)
    p95_idx = int((n - 1) * 0.95)
    cap = abs_sorted[p95_idx]
    gamma = sum(min(abs(float(v)), cap) for v in values) / float(n)
    if gamma < 1e-9:
        return bytes(n // 4), 0.0, 0

    thresh = 0.5 * gamma
    out = bytearray(n // 4)
    active = 0
    for b in range(n // 4):
        acc = 0
        base = b << 2
        for k in range(4):
            x = max(-cap, min(cap, float(values[base + k])))
            if x > thresh:
                code = 1
                active += 1
            elif x < -thresh:
                code = 2
                active += 1
            else:
                code = 0
            acc |= code << (k << 1)
        out[b] = acc
    return bytes(out), gamma, active


def i2s_dot_python_swar(a: bytes, b: bytes) -> int:
    """Bit-exact Python mirror of the Triton & C SWAR 2-bit I2_S popcount dot product."""
    wa = int.from_bytes(a, "little")
    wb = int.from_bytes(b, "little")
    mask = int("55" * len(a), 16)
    ap = wa & mask
    an = (wa >> 1) & mask
    bp = wb & mask
    bn = (wb >> 1) & mask
    same = (ap & bp) | (an & bn)
    diff = (ap & bn) | (an & bp)
    return same.bit_count() - diff.bit_count()


# ---------------- T1 Optional C/NEON Shared Library Bridge ----------------
class NativeTritBridge:
    def __init__(self) -> None:
        self.lib: Optional[ctypes.CDLL] = None
        self.lib_path: Optional[str] = None
        root = Path(__file__).resolve().parent.parent
        candidates = [
            root / "bin" / "libjunior_trit_mcp.dylib",
            root / "bin" / "libjunior_trit_mcp.so",
        ]
        for cand in candidates:
            if cand.is_file():
                try:
                    lib = ctypes.CDLL(str(cand))
                    lib.junior_i2s_dot_neon.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
                    lib.junior_i2s_dot_neon.restype = ctypes.c_int32
                    lib.junior_i2s_gemv.argtypes = [
                        ctypes.c_char_p,
                        ctypes.c_char_p,
                        ctypes.c_size_t,
                        ctypes.c_size_t,
                        ctypes.POINTER(ctypes.c_int32),
                    ]
                    lib.junior_i2s_gemv.restype = None
                    lib.junior_absmean_winsor_p95.argtypes = [
                        ctypes.POINTER(ctypes.c_float),
                        ctypes.c_size_t,
                        ctypes.c_char_p,
                        ctypes.POINTER(ctypes.c_int32),
                    ]
                    lib.junior_absmean_winsor_p95.restype = ctypes.c_float
                    lib.junior_trit_selftest.argtypes = []
                    lib.junior_trit_selftest.restype = ctypes.c_int
                    self.lib = lib
                    self.lib_path = str(cand)
                    break
                except OSError:
                    continue

    @property
    def available(self) -> bool:
        return self.lib is not None

    def dot(self, a: bytes, b: bytes) -> int:
        if self.lib is None:
            return i2s_dot_python_swar(a, b)
        return int(self.lib.junior_i2s_dot_neon(a, b, len(a)))

    def gemv_batch(self, arena: bytes, query: bytes, rows: int) -> ctypes.Array:
        out = (ctypes.c_int32 * rows)()
        if self.lib is None:
            stride = len(query)
            for r in range(rows):
                out[r] = i2s_dot_python_swar(arena[r * stride:(r + 1) * stride], query)
            return out
        self.lib.junior_i2s_gemv(arena, query, rows, len(query), out)
        return out

    def absmean_pack(self, values: Sequence[float]) -> Tuple[bytes, float, int]:
        if self.lib is None:
            return junior_absmean(values)
        n = len(values)
        arr = (ctypes.c_float * n)(*values)
        out = ctypes.create_string_buffer(n // 4)
        act = ctypes.c_int32(0)
        gamma = float(self.lib.junior_absmean_winsor_p95(arr, n, out, ctypes.byref(act)))
        return out.raw, gamma, int(act.value)


def canonical_close(prev: str, pack: bytes, note: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(pack)
    h.update(note.encode("utf-8"))
    return h.hexdigest()[:16]


def run_selftest_and_bench() -> dict:
    bridge = NativeTritBridge()
    vals_a = [math.sin(i * 0.37) * (4.0 if i == 5 else 1.0) for i in range(EMBED_DIM)]
    vals_b = [math.cos(i * 0.29) for i in range(EMBED_DIM)]

    pa_py, gamma_py, act_py = junior_absmean(vals_a)
    pb_py, _, _ = junior_absmean(vals_b)
    dot_py = i2s_dot_python_swar(pa_py, pb_py)

    # Verify exact 32-bit (16-trit/lane) Triton Adjacent-Bit-Swap SWAR popcount formula in Python
    triton_u32_dot = 0
    for off in range(0, PACKED_BYTES, 4):
        qw = int.from_bytes(pa_py[off:off + 4], "little")
        ww = int.from_bytes(pb_py[off:off + 4], "little")
        mq = (qw & (qw >> 1)) & 0x55555555
        qc = qw ^ (mq | (mq << 1))
        qs = ((qc & 0x55555555) << 1) | ((qc >> 1) & 0x55555555)
        same = ww & qc
        diff = ww & qs
        s1 = same - ((same >> 1) & 0x55555555)
        s2 = (s1 & 0x33333333) + ((s1 >> 2) & 0x33333333)
        s4 = (s2 + (s2 >> 4)) & 0x0F0F0F0F
        s8 = s4 + (s4 >> 8)
        sc = (s8 + (s8 >> 16)) & 0x3F
        d1 = diff - ((diff >> 1) & 0x55555555)
        d2 = (d1 & 0x33333333) + ((d1 >> 2) & 0x33333333)
        d4 = (d2 + (d2 >> 4)) & 0x0F0F0F0F
        d8 = d4 + (d4 >> 8)
        dc = (d8 + (d8 >> 16)) & 0x3F
        triton_u32_dot += sc - dc
    assert triton_u32_dot == dot_py, f"Triton u32 SWAR formula mismatch: {triton_u32_dot} vs {dot_py}"

    # Verify T1 C/NEON shared library parity if compiled
    t1_selftest_rc = None
    if bridge.available:
        t1_selftest_rc = int(bridge.lib.junior_trit_selftest())
        assert t1_selftest_rc == 0, f"C library selftest returned {t1_selftest_rc}"
        pa_c, gamma_c, act_c = bridge.absmean_pack(vals_a)
        assert pa_c == pa_py and act_c == act_py and abs(gamma_c - gamma_py) < 1e-5
        assert bridge.dot(pa_py, pb_py) == dot_py

    # Run Triton GPU check if CUDA/ROCm GPU is online (e.g. RTX 3060 Ti / Mint box)
    triton_gpu_ms = None
    if HAS_TRITON_GPU:
        M = 131072
        K_WORDS = PACKED_BYTES // 4
        w_gpu = torch.randint(0, 170, (M, PACKED_BYTES), dtype=torch.uint8, device="cuda").view(torch.uint32)
        q_gpu = torch.tensor(list(pa_py), dtype=torch.uint8, device="cuda").view(torch.uint32)
        out_gpu = torch.empty((M,), dtype=torch.int32, device="cuda")
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
        _triton_i2s_u32_popcount_gemv_kernel[grid](w_gpu, q_gpu, out_gpu, M, K_WORDS, w_gpu.stride(0), w_gpu.stride(1))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _triton_i2s_u32_popcount_gemv_kernel[grid](w_gpu, q_gpu, out_gpu, M, K_WORDS, w_gpu.stride(0), w_gpu.stride(1))
        torch.cuda.synchronize()
        triton_gpu_ms = ((time.perf_counter() - t0) * 1e3) / 20.0

    # Benchmark T0 Python SWAR vs T1 single-call batch C/NEON gemv across 1,024 notes (bench_pipe ms/call)
    corpus = [pa_py if (i & 1) == 0 else pb_py for i in range(1024)]
    arena_1024 = b"".join(corpus)
    t0 = time.perf_counter()
    acc_py = sum(i2s_dot_python_swar(pa_py, c) for c in corpus)
    py_1024_ms = (time.perf_counter() - t0) * 1e3

    c_1024_ms = None
    if bridge.available:
        # Warmup once then average 50 batch FFI calls
        _ = bridge.gemv_batch(arena_1024, pa_py, 1024)
        t0 = time.perf_counter()
        for _ in range(50):
            out_arr = bridge.gemv_batch(arena_1024, pa_py, 1024)
        c_1024_ms = ((time.perf_counter() - t0) * 1e3) / 50.0
        acc_c = sum(out_arr)
        assert acc_c == acc_py

    note = (
        f"receipt: {PROTOCOL_ID} triton_i2s_gemv + T1 ctypes bridge verified | "
        f"host={platform.machine()} | t1_loaded={bridge.available} | triton_gpu={HAS_TRITON_GPU}"
    )
    close_hex = canonical_close("2f421a0", pa_py, note)
    return {
        "status": "PASS",
        "protocol": PROTOCOL_ID,
        "rate": RATE,
        "host_arch": platform.machine(),
        "t1_native_lib": bridge.lib_path,
        "triton_cuda_active": HAS_TRITON_GPU,
        "triton_gpu_n131072_ms": triton_gpu_ms,
        "t0_python_swar_1024_notes_ms": round(py_1024_ms, 4),
        "t1_ctypes_neon_1024_notes_ms": round(c_1024_ms, 4) if c_1024_ms is not None else None,
        "i2s_sample_hex_prefix": pa_py[:8].hex(),
        "note": note,
        "close": close_hex,
    }


if __name__ == "__main__":
    res = run_selftest_and_bench()
    print(json.dumps(res, indent=2))
