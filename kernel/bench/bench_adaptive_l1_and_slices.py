# kernel/bench/bench_adaptive_l1_and_slices.py
# Protocol: goldend-osai-omega/1
"""Codifies:
1. Batched C11 L1 matrix 2-bitcount vs pure-distance top-k (k=5) exact parity + adaptive routing.
2. Interleaved median-of-7 A/B timings (synthetic=True, watts_measured=False).
3. Cross-check that identity_v2(), identity_binding.py, and juniorhome_tritpack_wrapper.py agree.
"""
from __future__ import annotations

import ctypes
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernel.bench.tritpack_compute_layer import (  # noqa: E402
    PROTOCOL,
    RATE,
    build_packed_matrix,
    route_key_2bitcount,
    to_bitplanes,
)
from kernel.c11.l1_cache import compile_l1_cached  # noqa: E402


class _TpbBatchStats(ctypes.Structure):
    _fields_ = [
        ("total_coords_visited", ctypes.c_int64),
        ("total_rows_abandoned", ctypes.c_int64),
        ("queries_processed", ctypes.c_int64),
    ]


def _rand_trits(rng: random.Random, dim: int, p: float) -> List[int]:
    return [(1 if rng.random() < 0.5 else -1) if rng.random() < p else 0 for _ in range(dim)]


def load_batch_lib() -> ctypes.CDLL:
    src = REPO_ROOT / "kernel" / "c11" / "tritpack_batch_adaptive.c"
    hdr = REPO_ROOT / "kernel" / "c11" / "tritpack_batch_adaptive.h"
    so = compile_l1_cached(src, hdr)
    lib = ctypes.CDLL(str(so))
    lib.tpb_kernel_identity.restype = ctypes.c_char_p
    lib.tp_route_key_matrix_planes.restype = ctypes.c_int
    lib.tp_route_key_matrix_planes.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.tp_pure_dist_topk_batch_i2s.restype = ctypes.c_int
    lib.tp_pure_dist_topk_batch_i2s.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(_TpbBatchStats),
    ]
    return lib


def choose_l1_strategy(dim: int, k_top: int) -> str:
    """Codified fde92d7 crossover rule: <=64-dim uses 2-bitcount word-scan; >64-dim uses pure-distance decode-skip."""
    return "l1_2bitcount_word_matrix" if dim <= 64 else f"l1_pure_dist_topk_k{k_top}"


def run_batch_parity_and_bench(dim: int, n_rows: int, n_queries: int, k_top: int, clustered: bool, lib: ctypes.CDLL) -> Dict[str, Any]:
    rng = random.Random(dim * 1000 + n_rows)
    if clustered:
        centers = [_rand_trits(rng, dim, 0.4) for _ in range(4)]
        rows = [
            [rng.choice((-1, 0, 1)) if rng.random() < 0.08 else v for v in centers[i % 4]]
            for i in range(n_rows)
        ]
        qs = [list(centers[i % 4]) for i in range(n_queries)]
    else:
        rows = [_rand_trits(rng, dim, 0.5) for _ in range(n_rows)]
        qs = [_rand_trits(rng, dim, 0.5) for _ in range(n_queries)]

    mat = build_packed_matrix(rows)
    mask64 = (1 << 64) - 1
    qp_w, qn_w, eq_list = [], [], []
    q_planes = []
    for q in qs:
        p, n, e = to_bitplanes(q)
        q_planes.append((p, n, e))
        eq_list.append(e)
        for w in range(mat.n_words):
            qp_w.append((p >> (64 * w)) & mask64)
            qn_w.append((n >> (64 * w)) & mask64)

    qp_arr = (ctypes.c_uint64 * len(qp_w))(*qp_w)
    qn_arr = (ctypes.c_uint64 * len(qn_w))(*qn_w)
    eq_arr = (ctypes.c_int64 * n_queries)(*eq_list)
    rp_arr = (ctypes.c_uint64 * len(mat.rp_words))(*mat.rp_words)
    rn_arr = (ctypes.c_uint64 * len(mat.rn_words))(*mat.rn_words)
    er_arr = (ctypes.c_int64 * n_rows)(*mat.energies)
    out_keys = (ctypes.c_int64 * (n_queries * n_rows))()

    flat_q = [v for q in qs for v in q]
    q_i8 = (ctypes.c_int8 * len(flat_q))(*flat_q)
    r_u8 = (ctypes.c_uint8 * len(mat.rows_i2s)).from_buffer_copy(mat.rows_i2s)
    out_idx = (ctypes.c_int64 * (n_queries * k_top))()
    out_tk = (ctypes.c_int64 * (n_queries * k_top))()
    stats = _TpbBatchStats()

    ref_topk: List[List[tuple]] = []
    for qp, qn, eq in q_planes:
        ks = [route_key_2bitcount(qp, qn, eq, rp, rn, er) for rp, rn, er in mat.py_planes]
        ranked = sorted(enumerate(ks), key=lambda pair: (-pair[1], pair[0]))[:k_top]
        ref_topk.append(ranked)

    rc_m = lib.tp_route_key_matrix_planes(qp_arr, qn_arr, eq_arr, n_queries, rp_arr, rn_arr, er_arr, n_rows, mat.n_words, out_keys)
    rc_p = lib.tp_pure_dist_topk_batch_i2s(q_i8, n_queries, r_u8, n_rows, dim, k_top, out_idx, out_tk, ctypes.byref(stats))
    if rc_m != 0 or rc_p != 0:
        raise AssertionError(f"c11_rc matrix={rc_m} pdist={rc_p}")

    for qi in range(n_queries):
        got = [(int(out_idx[qi * k_top + j]), int(out_tk[qi * k_top + j])) for j in range(k_top)]
        if got != ref_topk[qi]:
            raise AssertionError(f"topk_mismatch q={qi}: {got} != {ref_topk[qi]}")
        row_slice = [int(out_keys[qi * n_rows + r]) for r in range(n_rows)]
        got_mat = sorted(enumerate(row_slice), key=lambda pair: (-pair[1], pair[0]))[:k_top]
        if got_mat != ref_topk[qi]:
            raise AssertionError(f"matrix_mismatch q={qi}")

    t_l0, t_2bc, t_pdist = [], [], []
    for _ in range(7):
        t0 = time.perf_counter()
        for qp, qn, eq in q_planes:
            _ = [route_key_2bitcount(qp, qn, eq, rp, rn, er) for rp, rn, er in mat.py_planes]
        t_l0.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        lib.tp_route_key_matrix_planes(qp_arr, qn_arr, eq_arr, n_queries, rp_arr, rn_arr, er_arr, n_rows, mat.n_words, out_keys)
        t_2bc.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        lib.tp_pure_dist_topk_batch_i2s(q_i8, n_queries, r_u8, n_rows, dim, k_top, out_idx, out_tk, ctypes.byref(stats))
        t_pdist.append((time.perf_counter() - t0) * 1000.0)

    m0, m1, m2 = statistics.median(t_l0), statistics.median(t_2bc), statistics.median(t_pdist)
    return {
        "shape": f"{n_queries}q x {n_rows}x{dim} (k={k_top})",
        "clustered": clustered,
        "adaptive_pick": choose_l1_strategy(dim, k_top),
        "exact_topk_parity": True,
        "l0_py_2bc_ms": round(m0, 4),
        "l1_batch_2bc_ms": round(m1, 4),
        "l1_batch_pdist_topk_ms": round(m2, 4),
        "l1_batch_2bc_x": round(m0 / max(m1, 1e-9), 2),
        "l1_batch_pdist_topk_x": round(m0 / max(m2, 1e-9), 2),
        "visited_frac": round(stats.total_coords_visited / max(1, n_queries * n_rows * dim), 4),
        "rows_abandoned": int(stats.total_rows_abandoned),
    }


def cross_check_identity_surfaces() -> Dict[str, Any]:
    """Verify identity_v2(), identity_binding.py, and the tritpack wrapper agree."""
    import importlib.util

    from kernel.ui import identity_binding
    from kernel.ui import juniorhome_tritpack_wrapper as wrapper

    spec = importlib.util.spec_from_file_location(
        "landsea_identity_crosscheck",
        REPO_ROOT / "bench" / "landsea" / "identity.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("identity_v2_unloadable")
    ident = importlib.util.module_from_spec(spec)
    landsea = str(REPO_ROOT / "bench" / "landsea")
    inserted = landsea not in sys.path
    if inserted:
        sys.path.insert(0, landsea)
    try:
        spec.loader.exec_module(ident)
        v2 = ident.identity_v2()
    finally:
        if inserted and landsea in sys.path:
            sys.path.remove(landsea)

    binding = identity_binding.build_identity_binding()
    wrapped = wrapper.build_integrated_tritpack_status()
    bref = wrapped.get("identity_binding") or {}
    reg = binding.get("pin_registry") or {}

    checks = {
        "modules_28": v2.get("registry_modules") == 28 and reg.get("modules") == 28 and bref.get("modules") == 28,
        "sea_slots_pinned": v2.get("sea_registry_slot") is True and reg.get("sea_slot_present") is True and bref.get("sea_slots") == 1,
        "slot26_pinned": reg.get("slot26_present") is True and bref.get("slot26") is True,
        "auto_repair_false": binding.get("auto_repair") is False and bref.get("auto_repair") is False and wrapped.get("auto_repair") is False,
        "probe_only": v2.get("pin_status") == "pin:probe-only" and bref.get("pin_status") == "pin:probe-only",
        "seal_agree": bref.get("sha256_seal") == binding.get("sha256_seal") and bref.get("identity_seal_16") == v2.get("identity_seal"),
        "no_slot": v2.get("slot_label") == "no-slot" and bref.get("slot_label") == "no-slot",
        "repaired_false": binding.get("repaired") is False and v2.get("drift_repaired") is False,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "identity_seal_16": binding.get("identity_seal_16"),
        "sha256_seal": binding.get("sha256_seal"),
        "status": binding.get("status"),
        "auto_repair": binding.get("auto_repair"),
        "modules": reg.get("modules"),
    }


def main() -> int:
    lib = load_batch_lib()
    ident = cross_check_identity_surfaces()
    out = {
        "ok": bool(ident["ok"]),
        "protocol": PROTOCOL,
        "rate": RATE,
        "synthetic": True,
        "watts_measured": False,
        "kernel_identity": lib.tpb_kernel_identity().decode("utf-8"),
        "identity_convergence": ident,
        "registry_384x64_k5": run_batch_parity_and_bench(64, 384, 32, 5, False, lib),
        "clustered_1024x256_k5": run_batch_parity_and_bench(256, 1024, 16, 5, True, lib),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
