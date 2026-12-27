#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Pack 80 Horizon Trit-Pack Scoring, Filtering & Inference Math.

Distilled and codified from the Muse pack80 test bench (packs 44, 76, 77, 78,
79/across-matrix, and 80/stellation) as a pure-stdlib, zero-SVD, loopback-only
inference math substrate for JuniorHome.

Core mathematical invariants:
1. Canonical Winsor-P95 I2_S quantization (0.5*gamma threshold, {0:0, +1:1, -1:2},
   4 trits/byte padded to multiple of 4, 1e-9 zero-gamma floor).
2. Canonical obsidian_ledger close chaining: sha256(prev || pack || note)[:16].
3. Unified integer objective: key = 11*dot - 9*ham (rank-equivalent to bench
   float scorer), with:
   - pack76 2-bit_count route_key_planes: key = 29*a - 11*d - 9*(ea + eb)
   - pack44 exact energy-bound pruning: key <= 29*min(ea, eb) - 9*(ea + eb)
   - pack77 pure-distance matrix scan: 2*key = 11*eq - D, D = sum_i DIST_C[q_i][r_i]
   - pack79 across-matrix asymmetry D(q,r) - D(r,q) = 11*(eq - er),
     event-horizon abstention (D_h = 11*eq - 2*g, inside / photon / escaped),
     and deterministic kinematic meteor curriculum weighting
   - pack78 MemSys-style exact topk_exact (v2), greedy skip-oversize context_pack,
     greedy ham<=20 diversity curation (training surface separate from retrieval
     index), and exact near-dupe delta_etch
   - pack80 view-space stellation filter (stell-02-great-icosa only; negative
     results best_of_10, TOP3 routing fold, and photon_first are NOT wired).

Flags false, no network, no SVD, watts_measured=False, rejected-not-repaired.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from typing import Any, Callable, Iterable, Sequence

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
FLAGS = {
    "mint": False,
    "socket": False,
    "fetch": False,
    "model_pull": False,
    "ue5_launch": False,
    "ml_kem": False,
}
_I2S_ENC = {0: 0, 1: 1, -1: 2}
PHI = (1.0 + math.sqrt(5.0)) / 2.0

# pack77 per-coordinate pure-distance contribution table DIST_C[q + 1][r + 1]
DIST_C = (
    (-11, 29, 69),  # q = -1
    (18, 0, 18),    # q =  0
    (69, 29, -11),  # q = +1
)

# web3node quantum_mark branch thresholds: (q_thr, z_buy, z_sell)
BRANCHES = {
    "A": (0.90, -1.5, 1.5),
    "B": (0.75, -1.0, 1.2),
    "C": (0.98, -2.5, 2.5),
}

# Verified pack80 Muse test-bench calibration closes (x86_64, watts_measured=False)
PACK80_BENCH_CLOSES = {
    "pack44_trit_filter": "a45acba3fd3c442f",
    "pack76_route_key_2bc": "a625c5e3b8c3ab3c",
    "pack77_pure_distance": "c4c02b22eb07aaed",
    "pack78_memsys_infer": "fdde8c0c0e65883d",
    "pack79_across_matrix": "ce40169671daa2d9",
    "pack80_stellation_filter": "ee643d616abfa6f6",
}

# Guardrails from measured negative results in pack78/79/80 benches
NEGATIVE_RESULT_GUARDRAILS = {
    "photon_first_training": "rejected (0.4078 vs 0.4963 meteor_weight; boundary-only destroys centroid)",
    "stellation_best_of_10_routing": "rejected (0.3339 vs 0.3685 base; per-row key overfits selection)",
    "stellation_top3_fold_routing": "rejected (0.1925; sign-1/chiral members poison routing fold)",
    "deduped_retrieval_index": "rejected (0.3688 vs 0.5209; keep curated set for training diversity only)",
    "general_store_delta_etch": "rejected (2.04x-2.22x vs I2_S; near-dupe clusters ham<=20 only)",
    "kinship16_routing_fold": "rejected (pack73: 0.1745 vs 0.2492 base; structural diversity prior only, NOT a routing prior)",
    "dim64_native_stellation_routing": "falsified (pack83: stell-02 0.4342 / stell-01 0.4368 < 0.5007 identity bar; dim32 +0.0283 was a pair-avg bottleneck artifact)",
    "dim64_horizon_view_space_gate0": "falsified (pack83: 0.6140@0.3674 < base64 0.7052@0.3053; use native dim64 identity + horizon abstention)",
    "meteor256_budget_selection": "falsified (pack83: 0.3854 < stride256 0.4162; use soft all-row meteor weights, NEVER budget-select by weight)",
    "per_row_scoring_key_selection": "rejected (pack80/81/83: NEVER select or fold per-row by scoring key)",
}

# Verified Pack 84 manifest seal & base243 trit-layout metadata (339 files, i2s_mode=gaia, svd_removed=True)
PACK84_MANIFEST_SEAL = {
    "protocol": PROTOCOL,
    "rate": RATE,
    "close": "3ec0929443d5f03b",
    "prev_close": "e7544916d7c0d519",
    "aggregate_i2s_sha": "e4c88d4bb26d2898",
    "pack_sha256": "6e92b7243a345fd329fc420c355b27822d4f2d28e28656a8af8d1a56113b9963",
    "base_commit": "e8da99c793db2df26e0b503edec2765ac95fe801",
    "files_count": 339,
    "gate_key": -320,
    "i2s_mode": "gaia",
    "svd_removed": True,
    "peak_excluded": ("bench/trit_delta_scorer.py",),
    "trit_route_mask": "111111",
    "trit_layout": {
        "format": "base243",
        "bpw": 1.6,
        "actual_bpw": 1.6003,
        "crossover_z_exact": 0.4,
        "hysteresis_band": (0.375, 0.4),
        "n_trits": 21696,
        "i2s_bytes": 5424,
        "packed_bytes": 4340,
        "saved_vs_i2s": 1084,
        "zero_fraction": 0.3348,
        "roundtrip_exact": True,
    },
}

# Pack 81 + Pack 83 Refined Filter Rule
REFINED_FILTER_RULE = {
    "compressed_dim32": {
        "applies_when": "lossy or compressed input (dim <= 32, e.g. pair-avg bottleneck)",
        "transform": "stell-02-great-icosa",
        "apply_stellation": True,
        "measured_gain_dim32": "+0.0283 over base dim32 (pair-avg bottleneck artifact)",
    },
    "native_dim64": {
        "applies_when": "native full-resolution input (dim >= 64)",
        "transform": "identity",
        "apply_stellation": False,
        "horizon_abstention": True,
        "meteor_mode": "soft_all_row_weights",
        "identity_bar": 0.5007,
        "falsified_dim64_stell02": 0.4342,
        "falsified_dim64_stell01": 0.4368,
        "falsified_horizon_view_gate0": "0.6140@0.3674 < base64 0.7052@0.3053",
        "falsified_meteor256_selection": "0.3854 < stride256 0.4162",
    },
    "forbidden": (
        "dim64_stellation_routing",
        "meteor_budget_selection",
        "per_row_scoring_key_fold",
        "kinship16_routing_fold",
    ),
}

# Stellation view-space specifications (pack80: stell-02-great-icosa is sole measured routing win)
STELLATIONS = {
    "stell-01-convex-icosa": {"family": "regular", "stride": 1, "sign": 1, "cut": 0.00, "chiral": 0, "depth": 1},
    "stell-02-great-icosa": {"family": "regular_star", "stride": 5, "sign": 1, "cut": 0.15, "chiral": 0, "depth": 3},
    "stell-03-small-triambic": {"family": "uniform_dual", "stride": 2, "sign": 1, "cut": 0.10, "chiral": 0, "depth": 2},
    "stell-04-medial-triambic": {"family": "uniform_dual", "stride": 3, "sign": 1, "cut": 0.25, "chiral": 0, "depth": 3},
    "stell-05-great-triambic": {"family": "uniform_dual", "stride": 4, "sign": 1, "cut": 0.55, "chiral": 0, "depth": 4},
    "stell-06-comp-5-octa": {"family": "regular_compound", "stride": 3, "sign": 1, "cut": 0.20, "chiral": 0, "depth": 5},
    "stell-07-comp-5-tetra": {"family": "regular_compound", "stride": 2, "sign": 1, "cut": 0.15, "chiral": 1, "depth": 5},
    "stell-08-comp-10-tetra": {"family": "regular_compound", "stride": 2, "sign": 1, "cut": 0.15, "chiral": 2, "depth": 5},
    "stell-09-excavated-dodec": {"family": "other", "stride": 6, "sign": -1, "cut": 0.30, "chiral": 0, "depth": 4},
    "stell-10-final-stell": {"family": "other", "stride": 7, "sign": 1, "cut": 0.35, "chiral": 0, "depth": 7},
}


# --- Canonical Winsor-P95 I2_S & obsidian_ledger close ----------------------


def _check_trits(v: Sequence[int], name: str = "vector") -> list[int]:
    out = list(v)
    if not out or any(t not in (-1, 0, 1) or isinstance(t, bool) for t in out):
        raise ValueError(f"{name} must be non-empty trits in {{-1, 0, 1}}, rejected not repaired")
    return out


def pack_i2s_hex(trits: Sequence[int]) -> str:
    """Pack trits into canonical I2_S bytes ({0:0, +1:1, -1:2}, padded to multiple of 4)."""
    vals = _check_trits(trits, "trits")
    pad = (4 - (len(vals) % 4)) % 4
    padded = vals + ([0] * pad if pad else [])
    packed = bytearray(len(padded) // 4)
    for b in range(len(packed)):
        acc = 0
        for k in range(4):
            acc |= _I2S_ENC[padded[(b << 2) + k]] << (k << 1)
        packed[b] = acc
    return bytes(packed).hex()


def quantize_winsor_p95_i2s(xs: Sequence[float]) -> dict[str, Any]:
    """Canonical Winsor-P95 I2_S quantization matching kernel/bench/trit_score_filter.score."""
    vals = [float(v) for v in xs]
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError("input must be non-empty finite floats, rejected not repaired")
    n_orig = len(vals)
    pad = (4 - (n_orig % 4)) % 4
    padded = vals + ([0.0] * pad if pad else [])
    abs_sorted = sorted(abs(v) for v in padded)
    tau = abs_sorted[max(0, int(0.95 * (len(abs_sorted) - 1)))]
    clipped = [max(-tau, min(tau, v)) for v in padded]
    gamma = sum(abs(v) for v in clipped) / len(clipped)
    if gamma < 1e-9:
        gamma = 0.0
        trits_padded = [0] * len(clipped)
        packed = bytearray(len(trits_padded) // 4)
    else:
        thresh = 0.5 * gamma
        trits_padded = [1 if v > thresh else (-1 if v < -thresh else 0) for v in clipped]
        packed = bytearray(len(trits_padded) // 4)
        for b in range(len(packed)):
            acc = 0
            for k in range(4):
                acc |= _I2S_ENC[trits_padded[(b << 2) + k]] << (k << 1)
            packed[b] = acc
    trits = trits_padded[:n_orig]
    nz = sum(1 for t in trits if t != 0)
    return {
        "gamma": round(gamma, 6),
        "trits": trits,
        "i2s_hex": bytes(packed).hex(),
        "n": n_orig,
        "energy": round(nz / n_orig, 4),
        "mode": "canonical_winsor_p95_i2s",
    }


def obsidian_close(note: str, prev: str = "0" * 16, pack_hex: str = "") -> str:
    """Canonical obsidian_ledger close chaining: sha256(prev || pack || note)[:16]."""
    return hashlib.sha256((prev + pack_hex + note).encode("utf-8")).hexdigest()[:16]


# --- Pack 44 / Pack 76: Bit-plane exact scoring & energy-bound pruning ------


def planes_to_ints(pos: bytes, neg: bytes) -> tuple[int, int]:
    return int.from_bytes(pos, "big"), int.from_bytes(neg, "big")


def trits_to_planes(trits: Sequence[int]) -> tuple[int, int, int]:
    """Convert trit vector to (pos_int, neg_int, energy) bitplanes."""
    vals = _check_trits(trits, "trits")
    pos = neg = energy = 0
    dim = len(vals)
    for i, t in enumerate(vals):
        bit = 1 << (dim - 1 - i)
        if t == 1:
            pos |= bit
            energy += 1
        elif t == -1:
            neg |= bit
            energy += 1
    return pos, neg, energy


def trits_from_planes(pos: bytes, neg: bytes, dim: int = 64) -> list[int]:
    out = []
    for i in range(dim):
        bit = 1 << (7 - (i & 7))
        byte = i >> 3
        out.append(1 if pos[byte] & bit else (-1 if neg[byte] & bit else 0))
    return out


def dot_ham_fast(ap: int, an: int, bp: int, bn: int) -> tuple[int, int]:
    """Exact bitplane dot product and Hamming distance via big-int bit_count."""
    dot = (
        (ap & bp).bit_count()
        + (an & bn).bit_count()
        - (ap & bn).bit_count()
        - (an & bp).bit_count()
    )
    ham = (ap ^ bp).bit_count() + (an ^ bn).bit_count()
    return dot, ham


def route_key(dot: int, ham: int) -> int:
    """Exact integer route key: 11*dot - 9*ham."""
    return 11 * dot - 9 * ham


def route_key_planes(ap: int, an: int, bp: int, bn: int, ea: int, eb: int) -> int:
    """Pack 76 exact route key directly from bitplane ints in 2 bit_counts (not 6).

    Because pos/neg planes are disjoint within each vector (ap & an == 0, bp & bn == 0),
    agree = (ap & bp) | (an & bn) and disagree = (ap & bn) | (an & bp).
    Then dot = a - d, ham = ea + eb - 2*a, and key = 29*a - 11*d - 9*(ea + eb).
    """
    if (ap & an) != 0 or (bp & bn) != 0:
        raise ValueError("bitplanes must be disjoint (pos & neg == 0), rejected not repaired")
    a = ((ap & bp) | (an & bn)).bit_count()
    d = ((ap & bn) | (an & bp)).bit_count()
    return 29 * a - 11 * d - 9 * (ea + eb)


def key_upper_bound(ea: int, eb: int) -> int:
    """Exact energy upper bound on route_key: 29*min(ea, eb) - 9*(ea + eb)."""
    return 29 * (ea if ea < eb else eb) - 9 * (ea + eb)


def build_centroid_index(
    centroids: dict[str, tuple[bytes, bytes, int]], dim: int = 64
) -> dict[str, Any]:
    """Precompute centroid bitplane ints and per-energy bucket visit orders."""
    buckets: dict[int, list[tuple[str, int, int, int]]] = {}
    for dom, (cp, cn, ce) in centroids.items():
        cip, cin = planes_to_ints(cp, cn)
        buckets.setdefault(ce, []).append((dom, cip, cin, ce))
    order: dict[int, list[tuple[str, int, int, int]]] = {}
    for fe in range(dim + 1):
        entries: list[tuple[str, int, int, int]] = []
        for ce in sorted(buckets, key=lambda e: -key_upper_bound(fe, e)):
            entries.extend(buckets[ce])
        order[fe] = entries
    return {
        "dim": dim,
        "n_domains": len(centroids),
        "energies": sorted(buckets),
        "order_by_fe": order,
    }


def filter_route(
    file_planes: tuple[bytes, bytes, int],
    centroids: dict[str, tuple[bytes, bytes, int]],
    peak_keys: dict[str, int],
    dim: int = 64,
) -> tuple[str, int | None, dict[str, int]]:
    """Exact energy-bound pruned domain routing over bitplane centroids."""
    fp, fn = planes_to_ints(file_planes[0], file_planes[1])
    fe = file_planes[2]
    best_dom, best_key = "general", None
    evaluated = pruned = 0
    for dom, (cp, cn, ce) in centroids.items():
        bound = key_upper_bound(fe, ce)
        peak = peak_keys.get(dom)
        if best_key is not None and bound <= best_key and peak is not None and bound <= peak:
            pruned += 1
            continue
        evaluated += 1
        cip, cin = planes_to_ints(cp, cn)
        key = route_key_planes(fp, fn, cip, cin, fe, ce)
        if peak is None or key > peak:
            peak_keys[dom] = key
        if key > -29 * dim and (best_key is None or key > best_key):
            best_key, best_dom = key, dom
    return best_dom, best_key, {"evaluated": evaluated, "pruned": pruned}


def filter_route_indexed(
    file_planes: tuple[bytes, bytes, int],
    index: dict[str, Any],
    peak_keys: dict[str, int],
) -> tuple[str, int | None, dict[str, int]]:
    """Indexed exact energy-bound routing using precomputed centroid bitplane ints."""
    dim = index["dim"]
    fp, fn = planes_to_ints(file_planes[0], file_planes[1])
    fe = file_planes[2]
    best_dom, best_key = "general", None
    evaluated = pruned = 0
    for dom, cip, cin, ce in index["order_by_fe"][min(fe, dim)]:
        bound = key_upper_bound(fe, ce)
        peak = peak_keys.get(dom)
        if best_key is not None and bound <= best_key and peak is not None and bound <= peak:
            pruned += 1
            continue
        evaluated += 1
        key = route_key_planes(fp, fn, cip, cin, fe, ce)
        if peak is None or key > peak:
            peak_keys[dom] = key
        if key > -29 * dim and (best_key is None or key > best_key):
            best_key, best_dom = key, dom
    return best_dom, best_key, {"evaluated": evaluated, "pruned": pruned}


# --- Pack 77: Pure-distance linear matrix scan ------------------------------


def pure_distance(q: Sequence[int], r: Sequence[int]) -> dict[str, int]:
    """Exact pure distance D with 2*key == 11*eq - D (no dot needed in scan)."""
    qv = _check_trits(q, "q")
    rv = _check_trits(r, "r")
    if len(qv) != len(rv):
        raise ValueError("dim mismatch")
    l1 = l2 = dot = eq = er = 0
    d_sum = 0
    for a, b in zip(qv, rv):
        l1 += abs(a - b)
        l2 += (a - b) * (a - b)
        dot += a * b
        eq += a != 0
        er += b != 0
        d_sum += DIST_C[a + 1][b + 1]
    D = 11 * l2 + 18 * l1 - 11 * er
    key = route_key(dot, l1)
    assert D == d_sum and 2 * key == 11 * eq - D
    return {
        "D": D,
        "l1": l1,
        "l2sq": l2,
        "dot": dot,
        "ham": l1,
        "eq": eq,
        "er": er,
        "key": key,
    }


def _scan_order(q: Sequence[int], order: str) -> list[int]:
    n = len(q)
    if order == "ltr":
        return list(range(n))
    if order == "rtl":
        return list(range(n - 1, -1, -1))
    if order == "query_first":
        return sorted(range(n), key=lambda i: (q[i] == 0, i))
    raise ValueError(f"unknown order {order!r}")


def matrix_distance_scan(
    q: Sequence[int],
    rows: Sequence[Any],
    order: str = "query_first",
    gate_key: int | None = None,
) -> tuple[Any, int | None, dict[str, Any]]:
    """Exact argmin D (== argmax key) with early-abandon linear lower bound."""
    qv = _check_trits(q, "q")
    idx = _scan_order(qv, order)
    eq = sum(1 for a in qv if a != 0)
    rem_qnz = [0] * (len(idx) + 1)
    for p in range(len(idx) - 1, -1, -1):
        rem_qnz[p] = rem_qnz[p + 1] + (qv[idx[p]] != 0)
    gate_D = None if gate_key is None else 11 * eq - 2 * gate_key
    best_name: Any = None
    best_D: int | None = None
    visited = pruned = full = 0
    for row in rows:
        name, r = row if isinstance(row, tuple) else (None, row)
        if len(r) != len(qv):
            raise ValueError("dim mismatch")
        S = 0
        cut = False
        for p, i in enumerate(idx):
            a, b = qv[i], r[i]
            if b not in (-1, 0, 1) or isinstance(b, bool):
                raise ValueError("non-trit input rejected, not repaired")
            S += DIST_C[a + 1][b + 1]
            visited += 1
            lb = S - 11 * rem_qnz[p + 1]
            if (best_D is not None and lb >= best_D) or (gate_D is not None and lb > gate_D):
                pruned += 1
                cut = True
                break
        if cut:
            continue
        full += 1
        if best_D is None or S < best_D:
            best_D, best_name = S, name
    best_key = None if best_D is None else (11 * eq - best_D) // 2
    return (
        best_name,
        best_key,
        {
            "coords_visited": visited,
            "coords_total": len(rows) * len(qv),
            "visited_frac": round(visited / max(1, len(rows) * len(qv)), 4),
            "pruned_rows": pruned,
            "full_rows": full,
            "order": order,
            "best_D": best_D,
        },
    )


# --- Pack 79: Across-matrix event-horizon abstention & meteor curriculum ----


def across_asymmetry(q: Sequence[int], r: Sequence[int]) -> dict[str, int]:
    """Exact across-matrix asymmetry: D(q,r) - D(r,q) == 11*(eq - er), key symmetric."""
    a = pure_distance(q, r)
    b = pure_distance(r, q)
    assert a["key"] == b["key"]
    assert a["D"] - b["D"] == 11 * (a["eq"] - a["er"])
    return {
        "D_qr": a["D"],
        "D_rq": b["D"],
        "key": a["key"],
        "eq": a["eq"],
        "er": a["er"],
        "delta_D": a["D"] - b["D"],
    }


def horizon_radius(eq: int, gate_key: int) -> int:
    """Horizon radius D_h = 11*eq - 2*gate_key (rows with D <= D_h satisfy key >= gate_key)."""
    if eq < 0:
        raise ValueError("eq must be >= 0")
    return 11 * eq - 2 * gate_key


def quantum_mark(z: float, cur_vol: float, base_vol: float, branch: str = "A") -> dict[str, Any]:
    """Deterministic web3node quantum_mark depth indicator."""
    if branch not in BRANCHES:
        raise ValueError(f"unknown branch {branch!r}")
    zf, cv, bv = float(z), float(cur_vol), float(base_vol)
    if not all(math.isfinite(x) for x in (zf, cv, bv)):
        raise ValueError("finite inputs required, rejected not repaired")
    q_thr, z_buy, _ = BRANCHES[branch]
    psi = (2.0 * math.pi) ** -0.25 * math.exp(-(zf * zf) / 4.0)
    delta = max(cv - bv, 0.0)
    a_hat = delta / max(bv, 1e-9) + abs(z_buy) * 0.1
    q = 1.0 - math.exp(-(abs(zf) * a_hat))
    return {"q_mark": round(q, 4), "psi_amplitude": round(psi, 4), "horizon": q >= q_thr}


def gate_from_qmark(
    z: float,
    cur_vol: float,
    base_vol: float,
    branch: str = "A",
    gate_lo: int = -320,
    gate_hi: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Deeper q_mark yields a stricter (higher) key gate linearly in [gate_lo, gate_hi]."""
    q = quantum_mark(z, cur_vol, base_vol, branch)
    gate = round(gate_lo + q["q_mark"] * (gate_hi - gate_lo))
    return gate, q


def horizon_class(D: int, D_h: int, band: int = 110) -> str:
    """Classify row distance D relative to horizon D_h and photon band."""
    if band < 0:
        raise ValueError("band must be >= 0")
    if D <= D_h:
        return "inside"
    if D <= D_h + band:
        return "photon"
    return "escaped"


def polarity_mesh_project(features: Sequence[float]) -> dict[str, Any]:
    """7-in polarity mesh fold using canonical Winsor-P95 I2_S and softmax-free 2^trit AttnRes."""
    f = [float(x) for x in features]
    if len(f) != 7:
        raise ValueError("7-in polarity mesh needs exactly 7 features")
    if any(not math.isfinite(x) for x in f):
        raise ValueError("features must be finite")
    proj = []
    for node in range(7):
        s = 0.0
        for k in range(7):
            pol = 1.0 if ((node * (k + 1)) % 3) else -1.0
            s += pol * f[(k + node) % 7] / (1.0 + 0.1 * k)
        proj.append(s)
    q = quantize_winsor_p95_i2s(proj)
    trits = q["trits"]
    raw = [2.0 ** t for t in trits]
    tot = sum(raw)
    attn = [round(w / tot, 6) for w in raw]
    fold = sum(a * t for a, t in zip(attn, trits))
    return {
        "projections": [round(x, 6) for x in proj],
        "trits": trits,
        "i2s_hex": q["i2s_hex"],
        "attn_res": attn,
        "fold_score": round(fold, 6),
        "polarity": 1 if fold > 0.05 else (-1 if fold < -0.05 else 0),
    }


def horizon_partition(
    query: Sequence[int],
    rows: Sequence[Any],
    gate_key: int = -320,
    band: int = 110,
    prev: str = "0" * 16,
) -> dict[str, Any]:
    """Partition rows relative to event horizon; emit signal iff >= 1 row is inside."""
    q = _check_trits(query, "query")
    eq = sum(1 for t in q if t != 0)
    D_h = horizon_radius(eq, gate_key)
    parts: dict[str, list[dict[str, Any]]] = {"inside": [], "photon": [], "escaped": []}
    for row in rows:
        name, r = row if isinstance(row, tuple) else (None, row)
        d = pure_distance(q, _check_trits(r, "row"))
        parts[horizon_class(d["D"], D_h, band)].append(
            {"name": name, "D": d["D"], "key": d["key"], "ham": d["ham"]}
        )
    for v in parts.values():
        v.sort(key=lambda x: x["D"])
    n = max(1, len(rows))
    feats = [
        len(parts["inside"]) / n - 0.5,
        len(parts["photon"]) / n - 0.5,
        len(parts["escaped"]) / n - 0.5,
        (parts["inside"][0]["key"] / 704.0) if parts["inside"] else -0.5,
        eq / max(1, len(q)) - 0.5,
        gate_key / 320.0 if gate_key else 0.0,
        band / 110.0 - 0.5,
    ]
    mesh = polarity_mesh_project(feats)
    signal = mesh["polarity"] if parts["inside"] else 0
    note = (
        f"across horizon gate={gate_key} D_h={D_h} "
        f"in={len(parts['inside'])} photon={len(parts['photon'])} "
        f"esc={len(parts['escaped'])} signal={signal}"
    )
    close = obsidian_close(note, prev=prev, pack_hex=mesh["i2s_hex"])
    return {
        "gate_key": gate_key,
        "D_h": D_h,
        "band": band,
        "eq": eq,
        "partition": parts,
        "counts": {k: len(v) for k, v in parts.items()},
        "mesh": mesh,
        "signal": signal,
        "abstained": len(parts["inside"]) == 0,
        "prev": prev,
        "pack": mesh["i2s_hex"],
        "note": note,
        "close": close,
    }


def _seeded_trit(seed: str, i: int) -> int:
    return (hashlib.sha256(f"{seed}:{i}".encode("utf-8")).digest()[0] % 3) - 1


def meteor_row(
    D0: float,
    D_h: float,
    mass: float,
    seed: str = "meteor",
    steps: int = 60,
    v0: float = 0.0,
    gravity: float = 0.35,
    drag: float = 0.02,
    bias: int = 0,
) -> dict[str, Any]:
    """Deterministic kinematic meteor curriculum weighting for a training row."""
    if bias not in (-1, 0, 1) or isinstance(bias, bool):
        raise ValueError("bias must be a trit in {-1, 0, 1}")
    if steps < 1 or steps > 3600:
        raise ValueError("steps must be in 1..3600")
    if not all(math.isfinite(float(x)) for x in (D0, D_h, mass, v0)):
        raise ValueError("finite inputs required, rejected not repaired")
    x, v = (float(D0) - float(D_h)) / 20.0, float(v0)
    captured = 0 if x <= 0.0 else None
    traj = [round(x, 6)]
    for t in range(steps):
        if captured is not None:
            break
        a = (
            -gravity * min(max(float(mass), 1.0) / 64.0, 2.0)
            + bias * gravity
            + _seeded_trit(seed, t) * 0.5 * gravity
            - drag * v * abs(v) * 0.01
        )
        v += a
        x += v * 0.1
        traj.append(round(x, 6))
        if x <= 0.0:
            captured = t + 1
    v_esc = math.sqrt(2.0 * gravity * max(float(mass), 1.0) / max(x, 1.0))
    cls = "inside" if D0 <= D_h else ("photon" if D0 <= D_h + 110 else "escaped")
    if cls == "photon":
        w = 1.0
    elif cls == "inside":
        w = 0.25
    elif captured is not None:
        w = 0.5 + 0.5 * captured / steps
    else:
        w = 0.1
    return {
        "D0": D0,
        "D_h": D_h,
        "mass": mass,
        "class": cls,
        "captured_tick": captured,
        "final_x": round(x, 6),
        "final_v": round(v, 6),
        "v_escape": round(v_esc, 6),
        "weight": round(w, 6),
        "trajectory": traj,
    }


def training_records(
    centroids: Sequence[tuple[str, Sequence[int]]],
    rows: Sequence[tuple[str, str, Sequence[int]]],
    gate_key: int = -320,
    band: int = 110,
    seed: str = "across",
    prev: str = "0" * 16,
) -> dict[str, Any]:
    """Build receipt-chained JSONL-ready curriculum records using meteor weighting."""
    cents = {n: _check_trits(t, "centroid") for n, t in centroids}
    out = []
    chain = prev
    for rid, domain, trits in rows:
        if domain not in cents:
            raise ValueError(f"unknown domain {domain!r}")
        c = cents[domain]
        tv = _check_trits(trits, "row")
        d = pure_distance(c, tv)
        D_h = horizon_radius(d["eq"], gate_key)
        m = meteor_row(d["D"], D_h, mass=d["eq"], seed=f"{seed}:{rid}", bias=0)
        pack_hex = pack_i2s_hex(tv[:64])
        note = f"across train id={rid} domain={domain} D={d['D']} class={m['class']} w={m['weight']}"
        close = obsidian_close(note, prev=chain, pack_hex=pack_hex)
        out.append(
            {
                "id": rid,
                "domain": domain,
                "D": d["D"],
                "key": d["key"],
                "ham": d["ham"],
                "D_h": D_h,
                "class": m["class"],
                "captured_tick": m["captured_tick"],
                "weight": m["weight"],
                "prev": chain,
                "pack": pack_hex,
                "note": note,
                "close": close,
            }
        )
        chain = close
    return {
        "records": out,
        "chain_tip": chain,
        "counts": {c: sum(1 for r in out if r["class"] == c) for c in ("inside", "photon", "escaped")},
    }


# --- Pack 78: JuniorMemSys-style inference & training-data curation ---------


def ham_pq(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    """Exact bitplane Hamming distance for (pos, neg, energy) tuples."""
    return (a[0] ^ b[0]).bit_count() + (a[1] ^ b[1]).bit_count()


def bit_drift(a: tuple[int, int, int], b: tuple[int, int, int], dim: int = 64) -> float:
    return ham_pq(a, b) / max(1, dim)


def topk_exact(
    query: tuple[int, int, int],
    records: Sequence[tuple[int, int, int]],
    k: int = 5,
    exclude: int | None = None,
) -> tuple[list[tuple[int, int, int]], dict[str, int]]:
    """Pack 78 v2 exact top-k retrieval: inline bound + 2-bit_count route_key_planes.

    Matches brute sort by (-key, idx) exactly (ties resolved by ascending index).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    qp, qn, qe = query[0], query[1], query[2]
    cand: list[tuple[int, int]] = []
    kth_key: int | None = None
    evaluated = pruned = 0
    for idx, rec in enumerate(records):
        if idx == exclude:
            continue
        re = rec[2]
        if kth_key is not None and 29 * (qe if qe < re else re) - 9 * (qe + re) < kth_key:
            pruned += 1
            continue
        evaluated += 1
        a = ((qp & rec[0]) | (qn & rec[1])).bit_count()
        d = ((qp & rec[1]) | (qn & rec[0])).bit_count()
        key = 29 * a - 11 * d - 9 * (qe + re)
        if kth_key is None or key >= kth_key:
            cand.append((key, idx))
            if len(cand) >= k:
                if len(cand) == k or key > kth_key:
                    kth_key = sorted((c[0] for c in cand), reverse=True)[k - 1]
    cand.sort(key=lambda t: (-t[0], t[1]))
    best = [(i, key, ham_pq(query, records[i])) for key, i in cand[:k]]
    return best, {"evaluated": evaluated, "pruned": pruned, "k": k}


def context_pack(
    ranked: Sequence[tuple[int, int, int]],
    tokens_est: Sequence[int],
    budget: int,
) -> tuple[list[int], int]:
    """Greedy skip-oversize token budget packing (+19.6% records packed in pack78)."""
    if budget < 0:
        raise ValueError("budget must be >= 0")
    picked: list[int] = []
    used = 0
    for idx, _key, _ham in ranked:
        t = int(tokens_est[idx])
        if used + t <= budget:
            picked.append(idx)
            used += t
    return picked, used


def domain_round_robin(domains: Sequence[str]) -> list[int]:
    """Deterministic balanced visit order across sorted domains."""
    by: dict[str, list[int]] = {}
    for idx, dom in enumerate(domains):
        by.setdefault(dom, []).append(idx)
    order: list[int] = []
    pos = {d: 0 for d in by}
    doms = sorted(by)
    while len(order) < len(domains):
        for d in doms:
            if pos[d] < len(by[d]):
                order.append(by[d][pos[d]])
                pos[d] += 1
    return order


def curate_ham_diversity(
    records: Sequence[tuple[int, int, int]],
    domains: Sequence[str],
    r: int = 20,
    cap_per_domain: int | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Greedy ham<=r training-data diversity curation (domain round-robin).

    Retention rule (pack78): curated set is the training diversity surface ONLY;
    keep the full corpus as the inference retrieval index.
    """
    if len(records) != len(domains):
        raise ValueError("records and domains length mismatch")
    order = domain_round_robin(domains)
    kept: list[int] = []
    per_domain: dict[str, int] = {}
    skipped_dupe = skipped_cap = 0
    for idx in order:
        dom = domains[idx]
        if cap_per_domain is not None and per_domain.get(dom, 0) >= cap_per_domain:
            skipped_cap += 1
            continue
        rec = records[idx]
        if any(ham_pq(rec, records[j]) <= r for j in kept):
            skipped_dupe += 1
            continue
        kept.append(idx)
        per_domain[dom] = per_domain.get(dom, 0) + 1
    return kept, {
        "kept": len(kept),
        "total": len(records),
        "skipped_dupe_ham_le_r": skipped_dupe,
        "skipped_cap": skipped_cap,
        "r": r,
        "cap_per_domain": cap_per_domain,
        "per_domain_kept": dict(sorted(per_domain.items())),
        "retrieval_index_separate": True,
    }


def delta_etch(base_trits: Sequence[int], rec_trits: Sequence[int]) -> dict[str, Any]:
    """Exact near-dupe delta encoding (1B count + 1B/entry vs I2_S 2bpw)."""
    b = _check_trits(base_trits, "base_trits")
    r = _check_trits(rec_trits, "rec_trits")
    if len(b) != len(r):
        raise ValueError("dim mismatch")
    entries = [(i, rv) for i, (bv, rv) in enumerate(zip(b, r)) if bv != rv]
    i2s_bytes = (len(b) + 3) // 4
    etch_bytes = 1 + len(entries)
    return {
        "dim": len(b),
        "n_delta": len(entries),
        "entries": entries,
        "etch_bytes": etch_bytes,
        "i2s_bytes": i2s_bytes,
        "ratio_vs_i2s": round(etch_bytes / max(1, i2s_bytes), 4),
        "pays_vs_i2s": etch_bytes < i2s_bytes,
    }


def etch_apply(base_trits: Sequence[int], etch: dict[str, Any]) -> list[int]:
    """Exact reconstruction from base_trits + delta_etch payload."""
    out = _check_trits(base_trits, "base_trits")
    for idx, val in etch["entries"]:
        if val not in (-1, 0, 1):
            raise ValueError("invalid trit in etch")
        out[int(idx)] = int(val)
    return out


# --- Pack 80: View-space stellation filter (stell-02-great-icosa) -----------


def stellation_view(
    wave: Sequence[float],
    name: str = "stell-02-great-icosa",
) -> dict[str, Any]:
    """Apply a stellation linear filter + canonical Winsor-P95 I2_S quantization.

    Pack 80 verdict: fixed view-space stell-02-great-icosa is the sole measured
    routing win (+0.0283 over base dim32). Do NOT wire per-row best_of_10 or
    TOP3 fold routing.
    """
    if name not in STELLATIONS:
        raise ValueError(f"unknown stellation {name!r}")
    vals = [float(v) for v in wave]
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError("wave must be non-empty finite floats")
    spec = STELLATIONS[name]
    n = len(vals)
    stride = int(spec["stride"])
    depth = int(spec["depth"])
    chiral = int(spec["chiral"])
    sign = int(spec["sign"])
    cut = float(spec["cut"])
    max_abs = max((abs(v) for v in vals), default=1.0) or 1.0
    comb: list[float] = []
    for i in range(n):
        ac = 0.0
        for d in range(1, depth + 1):
            decay = PHI ** (d - 1)
            fwd = vals[(i + d * stride) % n]
            bwd = vals[(i - d * stride) % n]
            if chiral == 1:
                ac += fwd / decay
            elif chiral == 2:
                ac += 0.5 * (fwd + bwd) / decay
            else:
                ac += (vals[i] + fwd + bwd) / (3.0 * decay)
        ac *= sign
        if abs(ac) < cut * max_abs:
            ac = 0.0
        comb.append(ac)
    q = quantize_winsor_p95_i2s(comb)
    return {
        "slug": name,
        "family": spec["family"],
        "routing_recommended": name == "stell-02-great-icosa",
        "trits": q["trits"],
        "i2s_hex": q["i2s_hex"],
        "energy": q["energy"],
        "gamma": q["gamma"],
    }


# --- Unified Pack 80 Status & Selftest --------------------------------------


def pack80_status(prev: str = "0" * 16) -> dict[str, Any]:
    """Deterministic read-only Pack 80 horizon trit-math status receipt."""
    t0 = time.perf_counter()
    # 1. Exact 2-bit_count route_key_planes & pure_distance check
    q = [1, 0, -1, 1, 1, 0, -1, 0] * 4
    r = [1, -1, -1, 1, 0, 0, -1, 1] * 4
    qp = trits_to_planes(q)
    rp = trits_to_planes(r)
    rk_fast = route_key(*dot_ham_fast(qp[0], qp[1], rp[0], rp[1]))
    rk_2bc = route_key_planes(qp[0], qp[1], rp[0], rp[1], qp[2], rp[2])
    pd = pure_distance(q, r)
    asym = across_asymmetry(q, r)
    assert rk_fast == rk_2bc == pd["key"]

    # 2. Event-horizon partition + meteor curriculum smoke
    rows = [("near", q), ("mid", r), ("far", [-t for t in q])]
    hp = horizon_partition(q, rows, gate_key=0, band=110, prev=prev)
    m_photon = meteor_row(hp["D_h"] + 40, hp["D_h"], mass=hp["eq"], seed="pack80")

    # 3. MemSys topk_exact + context_pack + delta_etch smoke
    recs = [trits_to_planes(row[1]) for row in rows]
    topk, topk_stats = topk_exact(qp, recs, k=2)
    packed_idx, used_tok = context_pack(topk, [120, 200, 150], budget=350)
    etch = delta_etch(q, r)
    assert etch_apply(q, etch) == r

    # 4. Pack 80 view-space stellation stell-02-great-icosa filter
    wave = [math.sin(i * PHI) for i in range(32)]
    sv = stellation_view(wave, "stell-02-great-icosa")

    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    pack_hex = hp["pack"] + sv["i2s_hex"]
    note = (
        f"pack80_horizon key={rk_2bc} D={pd['D']} in={hp['counts']['inside']} "
        f"topk={len(topk)} stell02_e={sv['energy']}"
    )
    close = obsidian_close(note, prev=prev, pack_hex=pack_hex)
    return {
        "ok": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "flags": dict(FLAGS),
        "model_pull": False,
        "watts_measured": False,
        "svd": False,
        "c_kernel": False,
        "host_arch": platform.machine(),
        "parity": {
            "route_key_2bc_exact": rk_fast == rk_2bc == pd["key"],
            "pure_distance_identity_exact": 2 * pd["key"] == 11 * pd["eq"] - pd["D"],
            "across_asymmetry_exact": asym["delta_D"] == 11 * (asym["eq"] - asym["er"]),
            "delta_etch_roundtrip_exact": True,
        },
        "horizon": {
            "gate_key": hp["gate_key"],
            "D_h": hp["D_h"],
            "counts": hp["counts"],
            "signal": hp["signal"],
            "meteor_photon_weight": m_photon["weight"],
        },
        "memsys": {
            "topk_len": len(topk),
            "topk_evaluated": topk_stats["evaluated"],
            "context_pack_count": len(packed_idx),
            "context_pack_tokens": used_tok,
            "retrieval_index_separate": True,
        },
        "stellation": {
            "recommended_view": "stell-02-great-icosa",
            "energy": sv["energy"],
            "i2s_hex": sv["i2s_hex"],
        },
        "bench_closes": dict(PACK80_BENCH_CLOSES),
        "guardrails": dict(NEGATIVE_RESULT_GUARDRAILS),
        "ms": ms,
        "prev": prev,
        "pack": pack_hex,
        "note": note,
        "close": close,
    }



# --- Pack 81-84: Refined Filter Rule, i2s_hamming_batch & identity_v2 -------


def select_filter_policy(dim: int, compressed: bool = False) -> dict[str, Any]:
    """Pack 81 + Pack 83 Refined Filter Rule selector.

    - Lossy/compressed dim <= 32: symmetric view-space transform stell-02-great-icosa.
    - Native dim >= 64: identity + horizon abstention + soft all-row meteor weights.
    - Never wires dim64 stellation routing, meteor budget selection, or per-row key fold.
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError("dim must be a positive int, rejected not repaired")
    if not isinstance(compressed, bool):
        raise ValueError("compressed must be a bool, rejected not repaired")

    if dim <= 32 and compressed:
        return {
            "dim": dim,
            "compressed": True,
            "regime": "compressed_dim32",
            "transform": "stell-02-great-icosa",
            "apply_stellation": True,
            "horizon_abstention": True,
            "meteor_mode": "soft_all_row_weights",
            "budget_select_by_weight": False,
            "per_row_key_fold": False,
        }
    return {
        "dim": dim,
        "compressed": compressed,
        "regime": "native_dim64" if dim >= 64 else "uncompressed_identity",
        "transform": "identity",
        "apply_stellation": False,
        "horizon_abstention": True,
        "meteor_mode": "soft_all_row_weights",
        "budget_select_by_weight": False,
        "per_row_key_fold": False,
    }


def pack84_status(prev: str = "0" * 16) -> dict[str, Any]:
    """Deterministic read-only Pack 81-84 continuation status receipt."""
    import importlib.util
    from pathlib import Path as _Path

    t0 = time.perf_counter()
    p80 = pack80_status(prev=prev)

    pol_dim32 = select_filter_policy(32, compressed=True)
    pol_dim64 = select_filter_policy(64, compressed=False)
    refined_ok = (
        pol_dim32["transform"] == "stell-02-great-icosa"
        and pol_dim32["apply_stellation"] is True
        and pol_dim64["transform"] == "identity"
        and pol_dim64["apply_stellation"] is False
        and pol_dim64["budget_select_by_weight"] is False
        and pol_dim64["per_row_key_fold"] is False
    )

    # Pack 82: i2s_hamming_batch parity check
    from kernel.bench import i2s_protocol_opt as _i2s_opt

    p82 = _i2s_opt.verify_parity()
    p82_ok = bool(p82.get("ok") and p82.get("mismatches") == 0)

    # Pack 84: identity_v2() + Sea-as-Kernel-Filter Doctrine check
    repo_root = _Path(__file__).resolve().parents[2]
    id_path = repo_root / "bench" / "landsea" / "identity.py"
    id_v2: dict[str, Any] = {"ok": False, "reason": "identity.py missing"}
    if id_path.is_file():
        spec = importlib.util.spec_from_file_location("_landsea_identity_v2_ro", str(id_path))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            id_v2 = mod.identity_v2()

    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    pack_hex = p80["pack"] + str(id_v2.get("drift_mask_i2s_hex", "000000"))
    note = (
        f"pack84_status refined={int(refined_ok)} p82_ham={int(p82_ok)} "
        f"idv2={int(bool(id_v2.get('ok')))} manifest={PACK84_MANIFEST_SEAL['close']}"
    )
    close = obsidian_close(note, prev=prev, pack_hex=pack_hex)
    return {
        "ok": bool(p80["ok"] and refined_ok and p82_ok and id_v2.get("ok")),
        "protocol": PROTOCOL,
        "rate": RATE,
        "bind": BIND,
        "flags": dict(FLAGS),
        "model_pull": False,
        "watts_measured": False,
        "svd": False,
        "c_kernel": False,
        "host_arch": platform.machine(),
        "pack80_close": p80["close"],
        "refined_filter_rule": {
            "ok": refined_ok,
            "dim32_compressed": pol_dim32,
            "dim64_native": pol_dim64,
            "rule": REFINED_FILTER_RULE,
        },
        "pack82_i2s_hamming_batch": {
            "ok": p82_ok,
            "pairs_checked": p82.get("pairs_checked"),
            "batch_checked": p82.get("batch_checked"),
            "mismatches": p82.get("mismatches"),
            "max_dev": p82.get("max_dev"),
        },
        "pack84_identity_v2": {
            "ok": bool(id_v2.get("ok")),
            "slot": id_v2.get("slot"),
            "pin_status": id_v2.get("pin_status"),
            "registry_modules": id_v2.get("registry_modules"),
            "sea_registry_slot": id_v2.get("sea_registry_slot"),
            "sea_role": (id_v2.get("sea_kernel_filter") or {}).get("sea_role"),
            "legacy_identity_seal": id_v2.get("legacy_identity_seal"),
            "identity_v2_seal": id_v2.get("identity_v2_seal"),
            "drift_mask_i2s_hex": id_v2.get("drift_mask_i2s_hex"),
            "drift_mask_bytes": id_v2.get("drift_mask_bytes"),
            "drift_mask_purpose": id_v2.get("drift_mask_purpose"),
            "desktop_drift": id_v2.get("desktop_drift"),
        },
        "pack84_manifest": PACK84_MANIFEST_SEAL,
        "bench_closes": dict(PACK80_BENCH_CLOSES),
        "guardrails": dict(NEGATIVE_RESULT_GUARDRAILS),
        "ms": ms,
        "prev": prev,
        "pack": pack_hex,
        "note": note,
        "close": close,
    }


def selftest() -> dict[str, Any]:
    st = pack80_status()
    assert st["ok"] is True
    assert all(st["parity"].values())
    assert st["model_pull"] is False
    assert st["watts_measured"] is False
    assert st["svd"] is False
    assert st["horizon"]["meteor_photon_weight"] == 1.0
    assert len(st["close"]) == 16
    return {
        "ok": True,
        "selftest": "PASS",
        "close": st["close"],
        "parity": st["parity"],
        "stell02_hex": st["stellation"]["i2s_hex"],
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
