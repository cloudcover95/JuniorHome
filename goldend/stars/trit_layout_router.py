#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""STARS Phase 1: Adaptive Trit-Pack Layout Router & Exact Energy-Bound Pre-Filter.

Distribution-adaptive ternary layout dispatcher measuring per-block zero density
z = count(t == 0) / d and selecting among:
- i2_s        (2.00 bpw)       : hot L1/L2 search arenas (hot_arena=True)
- base243     (1.60 bpw)       : cold dense blocks with z < 0.375
- bitcos      (2 - z bpw)      : cold sparse blocks with z > 0.40
  (hysteresis band [0.375, 0.40] preserves prior layout to prevent boundary thrash,
   matching Pack 93 crossover_z_exact = 0.4)
- csr_ternary (< 1.0 bpw)      : ultra-sparse event-horizon deltas with z > 0.85

Exact Energy Upper-Bound Pre-Filter:
For q, r in {-1, 0, +1}^d with energy E_q = sum(|q_i|), E_r = sum(|r_i|):
    |<q, r>| <= min(E_q, E_r)
Therefore any record with min(E_q, E_r) < threshold is pruned with strictly ZERO
false negatives relative to brute-force exact ternary dot product.

Safety & Governance:
- binary_opaque exclusion for binary shards/meshes (.gguf, .int8, .blend, .glb, etc.)
- Forbidden path veto for 01_Legal/, 02_Assets/, JuniorSolana, and '..' traversal
- registry_slot=False (never alters config/pin_registry.toml 28-slot registry)
- Honesty flags: watts_measured=False, userspace_only=True, bios_kernel_boot=False,
  bios_kernel_v00_ready=False, model_pull=False, svd=False, parquet=False.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import PurePosixPath
from typing import Any, Mapping, Sequence

from .bitcos_codec import (
    BIND,
    PROTOCOL,
    RATE,
    _validate_trits,
    bitcos_payload_bytes,
    pack_base243,
    pack_bitcos,
    pack_csr_ternary,
    pack_i2s,
    unpack_base243,
    unpack_bitcos,
    unpack_csr_ternary,
    unpack_i2s,
)

HYSTERESIS_LOW_Z = 0.375
HYSTERESIS_HIGH_Z = 0.4
CSR_SPARSE_Z = 0.85

BINARY_OPAQUE_EXTS = frozenset({
    ".gguf",
    ".int8",
    ".blend",
    ".glb",
    ".stl",
    ".so",
    ".dylib",
    ".dll",
    ".safetensors",
    ".bin",
    ".onnx",
    ".pt",
    ".pth",
})

FORBIDDEN_PATH_TOKENS = ("01_legal", "02_assets", "juniorsolana", "..")


def is_binary_opaque(path: str) -> bool:
    """Return True if path has a binary_opaque artifact extension."""
    suffix = PurePosixPath(path.replace("\\", "/")).suffix.lower()
    return suffix in BINARY_OPAQUE_EXTS


def assert_safe_stars_path(path: str, *, reject_binary_opaque: bool = False) -> str:
    """Fail-closed path hygiene guard rejecting forbidden vaults/archives/traversal."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("empty_or_invalid_stars_path")
    norm = path.replace("\\", "/")
    parts = [p.lower() for p in PurePosixPath(norm).parts]
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in parts or (tok == "juniorsolana" and any(tok in p for p in parts)):
            raise ValueError(f"forbidden_stars_path_token:{tok}")
    if reject_binary_opaque and is_binary_opaque(norm):
        raise ValueError(f"binary_opaque_path_rejected:{norm}")
    return norm


def compute_zero_density(trits: Sequence[int]) -> float:
    """Compute exact zero density z = count(0) / len(trits)."""
    vals = _validate_trits(trits)
    if not vals:
        raise ValueError("empty_trit_vector_zero_density_undefined")
    zeros = sum(1 for t in vals if t == 0)
    return zeros / len(vals)


def select_layout(
    zero_density: float,
    *,
    hot_arena: bool = False,
    prev_layout: str | None = None,
    allow_csr: bool = True,
) -> dict[str, Any]:
    """Select canonical STARS ternary layout with Pack 93 [0.375, 0.4] hysteresis."""
    if isinstance(zero_density, bool) or not isinstance(zero_density, (int, float)):
        raise ValueError(f"invalid_zero_density_type:{zero_density!r}")
    z = float(zero_density)
    if not math.isfinite(z) or z < 0.0 or z > 1.0:
        raise ValueError(f"zero_density_out_of_bounds:{z!r}")
    if prev_layout is not None and prev_layout not in ("i2_s", "base243", "bitcos", "csr_ternary"):
        raise ValueError(f"unsupported_prev_layout:{prev_layout!r}")

    if hot_arena:
        layout = "i2_s"
        reason = "hot_l1_l2_arena"
    elif allow_csr and z > CSR_SPARSE_Z:
        layout = "csr_ternary"
        reason = "ultra_sparse_above_0.85"
    elif z < HYSTERESIS_LOW_Z:
        layout = "base243"
        reason = "dense_below_hysteresis_0.375"
    elif z > HYSTERESIS_HIGH_Z:
        layout = "bitcos"
        reason = "sparse_above_crossover_0.40"
    else:
        if prev_layout in ("base243", "bitcos"):
            layout = prev_layout
            reason = "hysteresis_band_hold_prev"
        else:
            layout = "base243"
            reason = "hysteresis_band_default_base243"

    return {
        "layout": layout,
        "zero_density": round(z, 6),
        "reason": reason,
        "hot_arena": bool(hot_arena),
        "crossover_z_exact": HYSTERESIS_HIGH_Z,
        "hysteresis_band": [HYSTERESIS_LOW_Z, HYSTERESIS_HIGH_Z],
        "csr_threshold_z": CSR_SPARSE_Z,
    }


def pack_adaptive(
    trits: Sequence[int],
    *,
    hot_arena: bool = False,
    prev_layout: str | None = None,
    allow_csr: bool = True,
    i2s_mode: str = "gaia_i2s",
) -> dict[str, Any]:
    """Adaptively pack a ternary vector and emit exact byte-budget metadata."""
    vals = _validate_trits(trits)
    n = len(vals)
    if n == 0:
        raise ValueError("empty_trit_vector_rejected")
    z = compute_zero_density(vals)
    nnz = sum(1 for t in vals if t != 0)
    decision = select_layout(z, hot_arena=hot_arena, prev_layout=prev_layout, allow_csr=allow_csr)
    layout = decision["layout"]

    if layout == "i2_s":
        raw = pack_i2s(vals, mode=i2s_mode)
        payload_bytes = len(raw)
    elif layout == "base243":
        raw = pack_base243(vals)
        payload_bytes = len(raw)
    elif layout == "bitcos":
        raw = pack_bitcos(vals)
        payload_bytes = bitcos_payload_bytes(n, nnz)
    elif layout == "csr_ternary":
        raw = pack_csr_ternary(vals)
        payload_bytes = len(raw) - 13  # raw index+sign payload
    else:
        raise ValueError(f"unexpected_layout:{layout!r}")

    i2s_baseline = (n + 3) // 4
    effective_bpw = (8.0 * payload_bytes) / n
    close_256 = hashlib.sha256(
        f"{PROTOCOL}|{layout}|{n}|{nnz}|".encode("utf-8") + raw
    ).hexdigest()

    return {
        "protocol": PROTOCOL,
        "layout": layout,
        "i2s_mode": i2s_mode if layout == "i2_s" else None,
        "length": n,
        "nnz": nnz,
        "zero_density": round(z, 6),
        "reason": decision["reason"],
        "wire_bytes": len(raw),
        "payload_bytes": payload_bytes,
        "effective_bpw": round(effective_bpw, 4),
        "i2s_baseline_bytes": i2s_baseline,
        "bytes_saved_vs_i2s": i2s_baseline - payload_bytes,
        "data_hex": raw.hex(),
        "close_256": close_256,
        "close": close_256[:16],
    }


def unpack_adaptive(envelope: Mapping[str, Any]) -> list[int]:
    """Losslessly unpack an envelope produced by pack_adaptive()."""
    layout = envelope.get("layout")
    data_hex = envelope.get("data_hex")
    n = envelope.get("length")
    if not isinstance(data_hex, str) or isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("invalid_adaptive_envelope")
    if layout == "i2_s":
        mode = envelope.get("i2s_mode") or "gaia_i2s"
        return unpack_i2s(data_hex, mode=mode, n_trits=n)
    if layout == "base243":
        return unpack_base243(data_hex, n_trits=n)
    if layout == "bitcos":
        out = unpack_bitcos(data_hex)
        if len(out) != n:
            raise ValueError(f"bitcos_envelope_length_mismatch:{len(out)}!={n}")
        return out
    if layout == "csr_ternary":
        out = unpack_csr_ternary(data_hex)
        if len(out) != n:
            raise ValueError(f"csr_envelope_length_mismatch:{len(out)}!={n}")
        return out
    raise ValueError(f"unsupported_envelope_layout:{layout!r}")


# ---------------------------------------------------------------------------
# Exact Energy Upper-Bound Pre-Filter: |<q, r>| <= min(E_q, E_r) (0 FN)
# ---------------------------------------------------------------------------

def trit_energy(trits: Sequence[int]) -> int:
    """Exact ternary L1/L2^2 energy E = sum(|t_i|) = nnz."""
    vals = _validate_trits(trits)
    return sum(1 for t in vals if t != 0)


def trit_dot(a: Sequence[int], b: Sequence[int]) -> int:
    """Multiply-free exact ternary dot product."""
    va = _validate_trits(a)
    vb = _validate_trits(b)
    if len(va) != len(vb):
        raise ValueError(f"trit_dot_dim_mismatch:{len(va)}!={len(vb)}")
    acc = 0
    for x, y in zip(va, vb):
        if x == 0 or y == 0:
            continue
        acc += 1 if x == y else -1
    return acc


def exact_energy_bound_search(
    query_trits: Sequence[int],
    catalog: Sequence[tuple[str, Sequence[int]] | Mapping[str, Any]],
    *,
    min_dot: int = 1,
    top_k: int = 5,
    skip_binary_opaque: bool = True,
) -> dict[str, Any]:
    """Exact top-K ternary retrieval with energy upper-bound pruning (0 FN).

    Prunes any candidate r where min(E_q, E_r) < effective_threshold before
    computing <q, r>. Because |<q, r>| <= min(E_q, E_r) holds identically for
    all ternary vectors, this filter has mathematically ZERO false negatives.
    """
    q = _validate_trits(query_trits)
    if not q:
        raise ValueError("empty_query_trits_rejected")
    if isinstance(min_dot, bool) or not isinstance(min_dot, int) or min_dot < 1:
        raise ValueError(f"min_dot_must_be_positive_int:{min_dot!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k_must_be_positive_int:{top_k!r}")

    e_q = sum(1 for t in q if t != 0)
    total = 0
    evaluated = 0
    pruned = 0
    opaque_skipped = 0
    candidates: list[tuple[int, str, int]] = []  # (score, record_id, e_r)
    effective_thresh = min_dot

    for item in catalog:
        total += 1
        if isinstance(item, Mapping):
            rec_id = str(item["id"])
            rec_trits = item["trits"]
            rec_path = item.get("path")
            if rec_path is not None:
                norm_path = assert_safe_stars_path(str(rec_path), reject_binary_opaque=False)
                if skip_binary_opaque and is_binary_opaque(norm_path):
                    opaque_skipped += 1
                    continue
        else:
            rec_id, rec_trits = item
            rec_id = str(rec_id)

        r = _validate_trits(rec_trits)
        if len(r) != len(q):
            raise ValueError(f"catalog_dim_mismatch:{rec_id}:{len(r)}!={len(q)}")
        e_r = sum(1 for t in r if t != 0)

        # Exact upper bound: <q, r> <= min(E_q, E_r)
        if min(e_q, e_r) < effective_thresh:
            pruned += 1
            continue

        evaluated += 1
        score = trit_dot(q, r)
        if score >= min_dot:
            candidates.append((score, rec_id, e_r))
            # Maintain top_k highest scores (deterministic tie-break on rec_id)
            candidates.sort(key=lambda x: (-x[0], x[1]))
            if len(candidates) > top_k:
                candidates = candidates[:top_k]
            if len(candidates) == top_k:
                # Only tighten strictly above kth score to preserve deterministic ties
                effective_thresh = max(min_dot, candidates[-1][0])

    matches = [
        {"id": rec_id, "dot": score, "energy": e_r}
        for score, rec_id, e_r in candidates
    ]
    denom = max(1, total - opaque_skipped)
    prune_ratio = round(pruned / denom, 6)
    digest = hashlib.sha256(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "e_q": e_q,
                "min_dot": min_dot,
                "top_k": top_k,
                "matches": matches,
                "pruned": pruned,
                "evaluated": evaluated,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "protocol": PROTOCOL,
        "query_dim": len(q),
        "query_energy": e_q,
        "matches": matches,
        "filter_stats": {
            "total": total,
            "evaluated": evaluated,
            "pruned": pruned,
            "opaque_skipped": opaque_skipped,
            "prune_ratio": prune_ratio,
            "min_dot": min_dot,
            "top_k": top_k,
            "exact_zero_fn": True,
        },
        "close_256": digest,
        "close": digest[:16],
    }


def stars_phase1_status() -> dict[str, Any]:
    """Read-only STARS Phase 1 self-verified telemetry receipt (zero I/O, pure stdlib)."""
    # 1. Verify adaptive layout transitions across dense, hysteresis, sparse, ultra-sparse
    d_dense = select_layout(0.335)
    d_hyst_hold_b243 = select_layout(0.39, prev_layout="base243")
    d_hyst_hold_bcos = select_layout(0.39, prev_layout="bitcos")
    d_sparse = select_layout(0.515)
    d_csr = select_layout(0.92)
    d_hot = select_layout(0.515, hot_arena=True)

    # 2. Roundtrip check across 64-trit representative vectors
    vec_dense = [((i * 5 + 1) % 3) - 1 for i in range(64)]  # z ~ 0.33
    vec_sparse = [0 if (i % 2 == 0) else (1 if i % 4 == 1 else -1) for i in range(64)]  # z = 0.50
    vec_ultra = [1 if i in (3, 19, 47) else (-1 if i == 61 else 0) for i in range(64)]  # z = 0.9375

    env_dense = pack_adaptive(vec_dense)
    env_sparse = pack_adaptive(vec_sparse)
    env_ultra = pack_adaptive(vec_ultra)
    env_hot = pack_adaptive(vec_sparse, hot_arena=True)

    roundtrip_exact = (
        unpack_adaptive(env_dense) == vec_dense
        and unpack_adaptive(env_sparse) == vec_sparse
        and unpack_adaptive(env_ultra) == vec_ultra
        and unpack_adaptive(env_hot) == vec_sparse
    )

    # 3. Exact energy-bound pruning verification (pruned > 0, 0 FN vs brute force)
    q = [1 if i < 24 else 0 for i in range(64)]
    cat = [
        {"id": "high_match", "trits": [1 if i < 20 else 0 for i in range(64)], "path": "docs/notes.md"},
        {"id": "mid_match", "trits": [1 if i < 12 else 0 for i in range(64)], "path": "kernel/a.py"},
        {"id": "low_energy_pruned_1", "trits": [1 if i < 2 else 0 for i in range(64)], "path": "kernel/b.py"},
        {"id": "low_energy_pruned_2", "trits": [1 if i < 3 else 0 for i in range(64)], "path": "kernel/c.py"},
        {"id": "opaque_shard", "trits": [1 if i < 24 else 0 for i in range(64)], "path": "models/weights.gguf"},
    ]
    search_res = exact_energy_bound_search(q, cat, min_dot=8, top_k=3)
    stats = search_res["filter_stats"]

    # Brute-force reference on non-opaque entries
    bf = sorted(
        (
            (trit_dot(q, item["trits"]), item["id"])
            for item in cat
            if not is_binary_opaque(item["path"]) and trit_dot(q, item["trits"]) >= 8
        ),
        key=lambda x: (-x[0], x[1]),
    )[:3]
    matched_pairs = [(m["dot"], m["id"]) for m in search_res["matches"]]
    zero_fn_exact = matched_pairs == bf

    ok = (
        d_dense["layout"] == "base243"
        and d_hyst_hold_b243["layout"] == "base243"
        and d_hyst_hold_bcos["layout"] == "bitcos"
        and d_sparse["layout"] == "bitcos"
        and d_csr["layout"] == "csr_ternary"
        and d_hot["layout"] == "i2_s"
        and roundtrip_exact
        and stats["pruned"] > 0
        and stats["opaque_skipped"] == 1
        and zero_fn_exact
    )

    close_256 = hashlib.sha256(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "ok": ok,
                "dense": env_dense["close_256"],
                "sparse": env_sparse["close_256"],
                "ultra": env_ultra["close_256"],
                "search": search_res["close_256"],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "protocol": PROTOCOL,
        "suite": "STARS",
        "phase": "phase_1_adaptive_trit_pack_core",
        "ok": ok,
        "rate": RATE,
        "bind": BIND,
        "registry_slots": 28,
        "registry_slot": False,
        "hysteresis_band": [HYSTERESIS_LOW_Z, HYSTERESIS_HIGH_Z],
        "crossover_z_exact": HYSTERESIS_HIGH_Z,
        "csr_threshold_z": CSR_SPARSE_Z,
        "layouts_verified": {
            "hot_arena": d_hot["layout"],
            "dense_0.335": d_dense["layout"],
            "hysteresis_hold_base243": d_hyst_hold_b243["layout"],
            "hysteresis_hold_bitcos": d_hyst_hold_bcos["layout"],
            "sparse_0.515": d_sparse["layout"],
            "ultra_sparse_0.92": d_csr["layout"],
        },
        "roundtrip_exact": roundtrip_exact,
        "energy_bound_filter": {
            "pruned": stats["pruned"],
            "evaluated": stats["evaluated"],
            "opaque_skipped": stats["opaque_skipped"],
            "prune_ratio": stats["prune_ratio"],
            "zero_fn_exact": zero_fn_exact,
        },
        "invariants": {
            "model_pull": False,
            "watts_measured": False,
            "userspace_only": True,
            "bios_kernel_boot": False,
            "bios_kernel_v00_ready": False,
            "svd": False,
            "parquet": False,
        },
        "close_256": close_256,
        "close": close_256[:16],
    }


def selftest() -> dict[str, Any]:
    st = stars_phase1_status()
    assert st["ok"] is True
    return {
        "protocol": PROTOCOL,
        "module": "goldend.stars.trit_layout_router",
        "selftest": "PASS",
        "roundtrip_exact": st["roundtrip_exact"],
        "pruned": st["energy_bound_filter"]["pruned"],
        "zero_fn_exact": st["energy_bound_filter"]["zero_fn_exact"],
        "close_256": st["close_256"],
        "close": st["close"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="STARS Phase 1 Adaptive Trit-Pack Router & Energy-Bound Filter")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    out = selftest() if args.selftest else stars_phase1_status()
    print(json.dumps(out, indent=2))
    return 0 if out.get("ok", out.get("selftest") == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
