#!/usr/bin/env python3
"""kernel/bench/bench_tritpack_codify.py
SPDX-License-Identifier: MIT
Codifies Packs 70-84 mathematical invariants, L0/L1 parity gates, and interleaved A/B timings.
Emits hash-chained JSONL receipts (sha256(prev||pack||note)[:16]) with synthetic & watts_measured=False labels.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from kernel.bench.tritpack_compute_layer import (
    GAIA_MAP,
    MS_MAP,
    PACK84_PREV_CLOSE,
    PROTOCOL,
    RATE,
    LayeredComputeRuntime,
    build_packed_matrix,
    curate_training_dedupe_f5,
    event_horizon_partition,
    junior_absmean,
    pack_i2s,
    pure_distance_l0,
    receipt_close,
    route_key_2bitcount,
    route_key_reference,
    soft_meteor_native_centroids,
    to_bitplanes,
    translate_i2s,
    unpack_i2s,
)


def _rand_trits(rng: random.Random, dim: int, nonzero_prob: float) -> List[int]:
    out = []
    for _ in range(dim):
        if rng.random() < nonzero_prob:
            out.append(1 if rng.random() < 0.5 else -1)
        else:
            out.append(0)
    return out


def verify_all_math_identities(rt: LayeredComputeRuntime) -> Dict[str, Any]:
    rng = random.Random(20261227)

    # 1. Dual-mode I2_S golden vector [0, 1, -1, 0] -> gaia "24", ms "49"
    v_gold = [0, 1, -1, 0]
    g_hex = pack_i2s(v_gold, GAIA_MAP).hex()
    m_hex = pack_i2s(v_gold, MS_MAP).hex()
    assert g_hex == "24", f"gaia_i2s mismatch: {g_hex}"
    assert m_hex == "49", f"ms_i2s mismatch: {m_hex}"
    assert translate_i2s(bytes.fromhex(g_hex), 4, GAIA_MAP, MS_MAP).hex() == "49"
    assert unpack_i2s(bytes.fromhex(g_hex), 4, GAIA_MAP) == tuple(v_gold)

    # 2. Invalid 0b11 trit code + non-finite float rejection (never silently repaired)
    bad_i2s_rejected = False
    try:
        unpack_i2s(bytes([0x03]), 4, GAIA_MAP)
    except ValueError:
        bad_i2s_rejected = True
    assert bad_i2s_rejected

    non_finite_rejected = False
    try:
        junior_absmean([0.1, float("nan"), -0.2, 0.5])
    except ValueError:
        non_finite_rejected = True
    assert non_finite_rejected

    # 3. Pack 76 & Pack 77 & Pack 79 identities across density edges
    densities = (0.0, 0.05, 0.33, 0.67, 1.0)
    checked_pairs = 0
    for dens in densities:
        for _ in range(200):
            q = _rand_trits(rng, 64, dens)
            r = _rand_trits(rng, 64, dens)
            qp, qn, eq = to_bitplanes(q)
            rp, rn, er = to_bitplanes(r)
            k_ref = route_key_reference(q, r)
            k_2bc = route_key_2bitcount(qp, qn, eq, rp, rn, er)
            assert k_ref == k_2bc, f"2bc mismatch: {k_ref} != {k_2bc}"
            d_qr = pure_distance_l0(q, r)
            d_rq = pure_distance_l0(r, q)
            assert 2 * k_ref == 11 * eq - d_qr, "pure_distance identity failed"
            assert d_qr - d_rq == 11 * (eq - er), "across-matrix asymmetry failed"
            checked_pairs += 1

    # 4. L0 vs L1 exact parity on 384x64 synthetic registry matrix
    rows = [_rand_trits(rng, 64, 0.5) for _ in range(384)]
    mat = build_packed_matrix(rows)
    queries = [_rand_trits(rng, 64, 0.5) for _ in range(16)]
    for q in queries:
        k0 = rt.batch_route_keys(q, mat, force_l0=True)
        k1 = rt.batch_route_keys(q, mat, force_l0=False)
        assert k0 == k1, "L0/L1 batch_route_keys mismatch"
        a0 = rt.pure_dist_argmin(q, mat, force_l0=True)
        a1 = rt.pure_dist_argmin(q, mat, force_l0=False)
        assert a0["best_idx"] == a1["best_idx"] and a0["best_dist"] == a1["best_dist"], (a0, a1)
        h0 = rt.pure_dist_horizon(q, mat, gate_key=-320, force_l0=True)
        h1 = rt.pure_dist_horizon(q, mat, gate_key=-320, force_l0=False)
        assert h0["inside_indices"] == h1["inside_indices"], (h0, h1)

    return {
        "i2s_gaia_hex": g_hex,
        "i2s_ms_hex": m_hex,
        "bad_trit_rejected": bad_i2s_rejected,
        "non_finite_rejected": non_finite_rejected,
        "checked_pairs": checked_pairs,
        "l0_l1_exact_parity": True,
    }


def benchmark_interleaved_ab(rt: LayeredComputeRuntime, rounds: int = 7) -> Dict[str, Any]:
    """Interleaved median-of-N A/B timing on synthetic 384x64 and clustered 1024x256 matrices."""
    rng = random.Random(77)

    rows_reg = [_rand_trits(rng, 64, 0.5) for _ in range(384)]
    mat_reg = build_packed_matrix(rows_reg)
    qs_reg = [_rand_trits(rng, 64, 0.5) for _ in range(32)]

    centers = [_rand_trits(rng, 256, 0.4) for _ in range(4)]
    rows_clu = []
    for i in range(1024):
        base = list(centers[i % 4])
        for j in range(256):
            if rng.random() < 0.08:
                base[j] = rng.choice((-1, 0, 1))
        rows_clu.append(base)
    mat_clu = build_packed_matrix(rows_clu)
    qs_clu = [list(centers[i % 4]) for i in range(16)]

    def _run_suite(mat, qs) -> Dict[str, Any]:
        t_l0_keys: List[float] = []
        t_l1_keys: List[float] = []
        t_l1_pdist: List[float] = []
        visited_fracs: List[float] = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            for q in qs:
                rt.batch_route_keys(q, mat, force_l0=True)
            t_l0_keys.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for q in qs:
                rt.batch_route_keys(q, mat, force_l0=False)
            t_l1_keys.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for q in qs:
                r = rt.pure_dist_argmin(q, mat, force_l0=False)
                visited_fracs.append(r.get("visited_frac", 1.0))
            t_l1_pdist.append((time.perf_counter() - t0) * 1000.0)

        m0 = statistics.median(t_l0_keys)
        m1 = statistics.median(t_l1_keys)
        mp = statistics.median(t_l1_pdist)
        return {
            "shape": f"{mat.n_rows}x{mat.dim}",
            "queries": len(qs),
            "l0_2bc_median_ms": round(m0, 4),
            "l1_2bc_median_ms": round(m1, 4),
            "l1_pure_dist_median_ms": round(mp, 4),
            "l1_2bc_vs_l0_x": round(m0 / max(m1, 1e-9), 3),
            "l1_pdist_vs_l0_x": round(m0 / max(mp, 1e-9), 3),
            "mean_coords_visited_frac": round(statistics.mean(visited_fracs), 4),
        }

    domain_rows = {
        "land": [tuple(r) for r in rows_reg[:192]],
        "sea": [tuple(r) for r in rows_reg[192:]],
    }
    centroids = soft_meteor_native_centroids(domain_rows)
    horiz = event_horizon_partition(centroids["land"], domain_rows["land"], gate_key=-320)
    curated = curate_training_dedupe_f5(
        [("land", r) for r in domain_rows["land"][:64]], ham_threshold=20
    )

    return {
        "synthetic": True,
        "watts_measured": False,
        "rounds": rounds,
        "registry_384x64": _run_suite(mat_reg, qs_reg),
        "clustered_1024x256": _run_suite(mat_clu, qs_clu),
        "slice1_centroids_built": sorted(centroids.keys()),
        "slice1_land_inside_horizon": len(horiz["inside"]),
        "slice3_curated_kept": curated["kept"],
        "slice3_retrieval_index_forbidden": curated["retrieval_index_forbidden"],
    }


def run_selftest(force_l0: bool = False, prev_close: str = PACK84_PREV_CLOSE) -> Dict[str, Any]:
    rt = LayeredComputeRuntime(force_l0=force_l0)
    try:
        identities = verify_all_math_identities(rt)
        bench = benchmark_interleaved_ab(rt, rounds=3)
        note = (
            f"layer={rt.active_layer}|pairs={identities['checked_pairs']}"
            f"|gaia={identities['i2s_gaia_hex']}|ms={identities['i2s_ms_hex']}"
        )
        close = receipt_close(prev_close, "pack85-tritpack-proto", note)
        return {
            "ok": True,
            "protocol": PROTOCOL,
            "rate": RATE,
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "prev_close": prev_close,
            "close": close,
            "runtime": rt.status,
            "identities": identities,
            "benchmarks": bench,
            "flags": {
                "mint": False, "socket": False, "fetch": False,
                "model_pull": False, "ue5_launch": False, "ml_kem": False,
                "svd": False, "parquet": False, "watts_measured": False,
            },
        }
    finally:
        rt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="JuniorHome TritPack benchmark & parity codifier")
    ap.add_argument("--force-l0", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--prev-close", default=PACK84_PREV_CLOSE, help="Pack84 close chain tip")
    ap.add_argument("--ledger-jsonl", type=Path, default=None)
    args = ap.parse_args()

    if args.selftest:
        payload = run_selftest(force_l0=args.force_l0, prev_close=args.prev_close)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("ok") else 1

    rt = LayeredComputeRuntime(force_l0=args.force_l0)
    try:
        identities = verify_all_math_identities(rt)
        bench = benchmark_interleaved_ab(rt, rounds=args.rounds)
        note = (
            f"layer={rt.active_layer}|pairs={identities['checked_pairs']}"
            f"|gaia={identities['i2s_gaia_hex']}|ms={identities['i2s_ms_hex']}"
        )
        close = receipt_close(args.prev_close, "pack85-tritpack-proto", note)
        payload: Dict[str, Any] = {
            "ok": True,
            "protocol": PROTOCOL,
            "rate": RATE,
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "prev_close": args.prev_close,
            "close": close,
            "runtime": rt.status,
            "identities": identities,
            "benchmarks": bench,
            "flags": {
                "mint": False, "socket": False, "fetch": False,
                "model_pull": False, "ue5_launch": False, "ml_kem": False,
                "svd": False, "parquet": False, "watts_measured": False,
            },
        }
        if args.ledger_jsonl is not None:
            args.ledger_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.ledger_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True) + "\n")
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
