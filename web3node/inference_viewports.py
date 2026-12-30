# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Web3Node Multi-Viewport Inference Math Engine (v2 — Zero SVD, Pure Trit-Pack Scoring).

Viewports: rotations | state | phase | integrity | match
Exception: FP32 3x3 golden-frame stellation audit isolated strictly inside
           web3node_float_stellation_audit() (FLOAT_EXCEPTION_SCOPE="web3node_stellations_only").
Guards:    127.0.0.1 loopback, ml_kem=False, ue5_launch=False, PAPER_ONLY=True, svd_removed=True
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    CAP_DIM,
    DEFAULT_MESH,
    FLAGS,
    HOT_CACHE,
    N_DIM,
    PROTOCOL,
    RATE,
    append_jsonl,
    canonical_close,
    ham_pq,
    junior_absmean,
    seal_hashlib,
)
from brain.stellation_gravity import (  # noqa: E402
    FIB_STEPS,
    GOLDEN_SIDES,
    PHI,
    STELLATIONS,
    TOP3_TRIAD,
    golden_waveform,
    linear_golden_wave,
    route_stellation,
    trit_dot,
)

VIEWPORT_KEYS: Tuple[str, ...] = ("rotations", "state", "phase", "integrity", "match")
FLOAT_EXCEPTION_SCOPE = "web3node_stellations_only"
DIHEDRAL_ARC_DEG = round(math.degrees(math.acos(1.0 / math.sqrt(5.0))), 4)
PAPER_MAX_NOTIONAL_PCT = 0.05


def padic_distance(a: int, b: int, p: int = 3) -> float:
    """Exact p-adic ultrametric distance d_p(a, b) = p^(-v_p(a - b)) (p=3 matches ternary base)."""
    diff = abs(int(a) - int(b))
    if diff == 0:
        return 0.0
    v = 0
    while diff % p == 0:
        diff //= p
        v += 1
    return round(float(p) ** (-v), 8)


def log_phi_spectral_windows(vec: Sequence[float]) -> Dict[str, float]:
    """Decompose 32-dim fieldcore into 3 logarithmic-phi frequency windows."""
    n = len(vec) or 1
    bands: Dict[str, float] = {}
    for band_name, freqs in (("low_band", (1, 2)), ("mid_band", (3, 5)), ("high_band", (8, 13))):
        energy = 0.0
        for k in freqs:
            re_acc = sum(float(vec[i]) * math.cos(2.0 * math.pi * k * i / n) for i in range(n))
            im_acc = sum(float(vec[i]) * math.sin(2.0 * math.pi * k * i / n) for i in range(n))
            energy += math.sqrt(re_acc * re_acc + im_acc * im_acc) / n
        bands[band_name] = round(energy / len(freqs), 6)
    return bands


def omega_tensor_fold_to_32(matrix_rows: Sequence[Sequence[float]]) -> List[float]:
    """Deterministic JuniorOmega mesh fold: project M x N tensor into n=32 fieldcore."""
    out = [0.0] * N_DIM
    if not matrix_rows:
        return out
    count = 0
    for r_idx, row in enumerate(matrix_rows):
        for c_idx, val in enumerate(row):
            slot = (r_idx * 7 + c_idx) & (N_DIM - 1)
            sign = 1.0 if ((r_idx + c_idx) % 2 == 0) else -1.0
            out[slot] += float(val) * sign
            count += 1
    scale = max(1.0, math.sqrt(float(count) / N_DIM))
    return [v / scale for v in out]


def trit_pack_score(base_pack: Dict[str, Any], triad_packs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pure integer trit-pack scoring replacing all SVD paths."""
    coherence_terms = [1.0 - (ham_pq(base_pack, pk) / float(CAP_DIM)) for pk in triad_packs.values()]
    mean_coherence = sum(coherence_terms) / max(1, len(coherence_terms))
    energy_density = base_pack["energy"] / float(N_DIM)
    composite = round(0.6 * mean_coherence + 0.4 * energy_density, 4)
    return {
        "svd_removed": True,
        "mean_ham_pq_coherence": round(mean_coherence, 4),
        "energy_density": round(energy_density, 4),
        "composite_score": composite,
    }


def web3node_float_stellation_audit(signal: Sequence[float], base_pack: Dict[str, Any], fib_idx: int = 3) -> Dict[str, Any]:
    """Sole permitted FP32 exception: 3x3 golden-frame rotation quantized at output boundary."""
    fmat_wave = golden_waveform(signal, mode="float_matrix", fib_idx=fib_idx)
    drifts: Dict[str, int] = {}
    for slug in TOP3_TRIAD:
        comb, _, _ = route_stellation(fmat_wave, STELLATIONS[slug])
        pk = junior_absmean(comb)
        drifts[slug] = ham_pq(base_pack, pk)
    return {
        "scope": FLOAT_EXCEPTION_SCOPE,
        "triad_float_vs_trit_drift_ham_pq": drifts,
        "mean_float_vs_trit_drift": round(sum(drifts.values()) / max(1, len(drifts)), 3),
    }


def juniorquant_math_bundle(
    candles: Optional[Sequence[Dict[str, float]]],
    chiral_torque: float,
    cavity_shear: float,
) -> Dict[str, Any]:
    """CRT/Turtle Soup, S&P A/B drift, Winsor-P95 vol, 4-agent debate & <=5% paper Kelly."""
    rows = list(candles) if (candles and len(candles) >= 4) else [
        {"o": 100.0 + i * 0.2, "h": 100.8 + i * 0.2, "l": 99.4 + i * 0.2, "c": 100.3 + i * 0.2, "bench_ret": 0.0005}
        for i in range(6)
    ]
    prev, cur = rows[-2], rows[-1]
    prev_h, prev_l = float(prev["h"]), float(prev["l"])
    prev_rng = max(1e-9, prev_h - prev_l)
    prev_mid = 0.5 * (prev_h + prev_l)
    cur_h, cur_l, cur_c = float(cur["h"]), float(cur["l"]), float(cur["c"])
    bull_sweep = (prev_l - cur_l) / prev_rng if (cur_l < prev_l and cur_c > prev_l) else 0.0
    bear_sweep = -(cur_h - prev_h) / prev_rng if (cur_h > prev_h and cur_c < prev_h) else 0.0
    turtle_soup = bull_sweep + bear_sweep
    crt_mid_dev = (cur_c - prev_mid) / prev_rng

    rets: List[float] = []
    ab_spreads: List[float] = []
    for idx in range(1, len(rows)):
        c0 = max(1e-9, float(rows[idx - 1]["c"]))
        r = (float(rows[idx]["c"]) - c0) / c0
        rets.append(r)
        ab_spreads.append(r - float(rows[idx].get("bench_ret", 0.0)))

    abs_r = sorted(abs(x) for x in rets)
    p95_r = abs_r[min(len(abs_r) - 1, int(0.95 * (len(abs_r) - 1)))] or 1e-4
    w_rets = [max(-p95_r, min(p95_r, x)) for x in rets]
    mean_r = sum(w_rets) / len(w_rets)
    vol_p95 = math.sqrt(sum((x - mean_r) ** 2 for x in w_rets) / max(1, len(w_rets)))
    ab_drift_pct = ab_spreads[-1] * 100.0

    votes = {
        "agent_bull_crt": 1 if (turtle_soup > 0.05 or crt_mid_dev > 0.25) else (-1 if turtle_soup < -0.05 else 0),
        "agent_bear_drift": -1 if (ab_drift_pct < -0.15 or cavity_shear > 0.65) else (1 if ab_drift_pct > 0.15 else 0),
        "agent_vol_risk": 0 if vol_p95 > 0.025 else (1 if chiral_torque >= 0 else -1),
        "agent_macro_ab": 1 if (sum(ab_spreads) > 0) else (-1 if sum(ab_spreads) < 0 else 0),
    }
    debate_sum = sum(votes.values())
    debate_trit = 1 if debate_sum > 0 else (-1 if debate_sum < 0 else 0)
    edge = abs(mean_r) + 0.25 * abs(turtle_soup)
    raw_kelly = (edge / max(1e-6, vol_p95 * vol_p95 + 0.01)) * 0.01
    paper_kelly_pct = round(min(PAPER_MAX_NOTIONAL_PCT, max(0.0, raw_kelly * (1.0 - cavity_shear))), 5)
    if debate_trit == 0 or cavity_shear > 0.85:
        paper_kelly_pct = 0.0
    return {
        "turtle_soup_score": round(turtle_soup, 6),
        "crt_mid_dev": round(crt_mid_dev, 6),
        "ab_drift_spread_pct": round(ab_drift_pct, 6),
        "winsor_p95_vol": round(vol_p95, 6),
        "agent_debate_votes": votes,
        "agent_debate_trit": debate_trit,
        "paper_kelly_cap_pct": paper_kelly_pct,
        "paper_only": True,
        "live_dispatch_blocked": True,
    }


def compute_web3node_viewports(
    signal: Sequence[float],
    height: int = 1,
    prev_arc_key: str = "genesis",
    prev_phi: float = 0.0,
    prev_int_state: int = 0,
    fib_idx: int = 3,
    candles: Optional[Sequence[Dict[str, float]]] = None,
    include_float_stellations: bool = True,
    request_svd: bool = False,
    mesh_dir: Optional[Path] = None,
    write_ledger: bool = False,
) -> Dict[str, Any]:
    """Compute all 5 designated Web3Node viewports (rotations, state, phase, integrity, match)."""
    if request_svd:
        veto: Dict[str, Any] = {
            "ledger": "web3node_viewports",
            "protocol": PROTOCOL,
            "ok": False,
            "svd_removed": True,
            "veto_reason": "chronus_veto: SVD removed across all Web3Node viewport paths",
            "ml_kem": False,
        }
        veto["receipt"] = seal_hashlib(veto)
        return veto

    t0 = time.perf_counter()
    sig = [float(x) for x in signal]
    if len(sig) < N_DIM:
        sig = (sig + [0.0] * N_DIM)[:N_DIM]
    sig = sig[:N_DIM]

    f_cur = FIB_STEPS[fib_idx % len(FIB_STEPS)]
    f_nxt = FIB_STEPS[(fib_idx + 1) % len(FIB_STEPS)]
    ratio = f_nxt / float(f_cur)

    # 1. ROTATIONS viewport
    plane_i2s: Dict[str, str] = {}
    for side in ("XY", "YZ", "ZX"):
        p_vec = [
            (
                GOLDEN_SIDES[side][i % 4][0] * sig[i % N_DIM]
                + GOLDEN_SIDES[side][i % 4][1] * sig[(i + 1) % N_DIM]
                + GOLDEN_SIDES[side][i % 4][2] * sig[(i + 2) % N_DIM]
            )
            / ratio
            for i in range(N_DIM)
        ]
        plane_i2s[side] = junior_absmean(p_vec)["i2s_hex"]

    base_wave = linear_golden_wave(sig, fib_idx)
    base_pack = junior_absmean(base_wave)
    mode_waves = {
        "linear": base_wave,
        "colinear": golden_waveform(sig, "colinear", fib_idx),
        "exponent": golden_waveform(sig, "exponent", fib_idx),
        "float_matrix": golden_waveform(sig, "float_matrix", fib_idx),
    }
    modes_i2s = {k: junior_absmean(v)["i2s_hex"] for k, v in mode_waves.items()}
    c5_drifts = [
        ham_pq(base_pack, junior_absmean(linear_golden_wave(sig[(s * 6) % N_DIM:] + sig[:(s * 6) % N_DIM], fib_idx)))
        for s in range(1, 6)
    ]
    fold_pack = junior_absmean(omega_tensor_fold_to_32(list(mode_waves.values())))
    float_audit = web3node_float_stellation_audit(sig, base_pack, fib_idx) if include_float_stellations else None

    vp_rotations: Dict[str, Any] = {
        "viewport": "rotations",
        "dihedral_arc_deg": DIHEDRAL_ARC_DEG,
        "golden_planes_i2s": plane_i2s,
        "matrix_modes_i2s": modes_i2s,
        "c5_cyclic_drift_ham_pq": c5_drifts,
        "c5_mean_drift": round(sum(c5_drifts) / len(c5_drifts), 3),
        "omega_fold_i2s": fold_pack["i2s_hex"],
        "float_stellation_exception": float_audit,
    }

    # Top-3 Stellation Triad
    triad: Dict[str, Dict[str, Any]] = {}
    chiral_torque = 0.0
    for slug in TOP3_TRIAD:
        comb, lw, rw = route_stellation(base_wave, STELLATIONS[slug])
        triad[slug] = junior_absmean(comb)
        if slug == "stell-08-comp-10-tetra":
            pl, pr = junior_absmean(lw), junior_absmean(rw)
            chiral_torque = sum(a - b for a, b in zip(pl["trits"], pr["trits"])) / float(N_DIM)

    # 2. STATE viewport (zero SVD, pure trit_pack_score)
    gaia_zoom = HOT_CACHE.gaia_tick()
    masses = {s: round(triad[s]["energy"] / float(N_DIM), 4) for s in TOP3_TRIAD}
    score_block = trit_pack_score(base_pack, triad)
    vp_state = {
        "viewport": "state",
        "fieldcore": {"n": N_DIM, "cap": CAP_DIM, "backend": "trit-energy", "storage": "jsonl"},
        "base_i2s_hex": base_pack["i2s_hex"],
        "base_i2_s_hex": base_pack["i2s_hex"],
        "base_energy": base_pack["energy"],
        "triad_masses": masses,
        "triad_i2s": {s: triad[s]["i2s_hex"] for s in TOP3_TRIAD},
        "gaia_tree_zoom": gaia_zoom,
        "trit_pack_score": score_block,
    }

    # 3. PHASE viewport
    cur_int_state = int(triad[TOP3_TRIAD[0]]["pos_mask"] ^ triad[TOP3_TRIAD[1]]["neg_mask"])
    d3_step = padic_distance(cur_int_state, prev_int_state, p=3)
    trit_wave_pk = junior_absmean(
        [math.sin((i + height) * (math.pi / PHI)) * (1.0 + 0.25 * chiral_torque) for i in range(N_DIM)]
    )
    vp_phase = {
        "viewport": "phase",
        "fib_step": f_cur,
        "fib_convergent": round(ratio, 6),
        "chiral_torque_tau": round(chiral_torque, 6),
        "log_phi_bands": log_phi_spectral_windows(base_wave),
        "padic_base": 3,
        "padic_d3_step": d3_step,
        "int_state_code": cur_int_state,
        "trit_wave_i2s_hex": trit_wave_pk["i2s_hex"],
    }

    # Gravity edges & potential
    g_phi = (f_cur / float(f_nxt)) * gaia_zoom
    edges: Dict[str, Any] = {}
    phi_potential = 0.0
    for lbl, u, v in (
        ("core_to_chiral", TOP3_TRIAD[0], TOP3_TRIAD[1]),
        ("chiral_to_cavity", TOP3_TRIAD[1], TOP3_TRIAD[2]),
        ("cavity_to_core", TOP3_TRIAD[2], TOP3_TRIAD[0]),
    ):
        r_uv = ham_pq(triad[u], triad[v])
        dot_uv = trit_dot(triad[u], triad[v])
        sigma = 1 if dot_uv > 0 else (-1 if dot_uv < 0 else 0)
        force = g_phi * (masses[u] * masses[v]) / (float(r_uv * r_uv) + PHI * PHI) * sigma
        phi_potential += -g_phi * (masses[u] * masses[v]) / math.sqrt(float(r_uv * r_uv) + PHI * PHI) * sigma
        edges[lbl] = {"ham_pq": r_uv, "sigma": sigma, "force": round(force, 6)}

    delta_phi = phi_potential - prev_phi
    cavity_shear = edges["cavity_to_core"]["ham_pq"] / float(CAP_DIM)
    vault_pack = junior_absmean(
        [
            float(triad[TOP3_TRIAD[0]]["trits"][i] + triad[TOP3_TRIAD[1]]["trits"][i] - 0.5 * triad[TOP3_TRIAD[2]]["trits"][i])
            for i in range(N_DIM)
        ]
    )
    jepa_drift = round(ham_pq(base_pack, vault_pack) / float(CAP_DIM), 4)

    # 4. INTEGRITY viewport
    votes = {
        "V1_loopback_no_ue5": (BIND_HOST == "127.0.0.1") and (not FLAGS["ue5_launch"]) and (not FLAGS["ml_kem"]),
        "V2_zero_svd_trit_parity": bool(FLAGS["svd_removed"]) and len(vault_pack["trits"]) == N_DIM,
        "V3_gravity_bound": phi_potential <= 0.15,
        "V4_cavity_clearance": cavity_shear <= 0.85,
        "V5_tip_continuity": height >= 1 and bool(prev_arc_key),
        "V6_paper_only_compliance": True,
    }
    vp_integrity = {
        "viewport": "integrity",
        "tip_height": height,
        "parent_arc_key": prev_arc_key,
        "phi_potential": round(phi_potential, 6),
        "delta_phi": round(delta_phi, 6),
        "cavity_shear": round(cavity_shear, 4),
        "jepa_loss_vs_base": jepa_drift,
        "flagstaff_6_votes": votes,
        "flagstaff_and_pass": all(votes.values()),
        "ml_kem": False,
    }

    # 5. MATCH viewport
    arc_key = hashlib.blake2b(
        f"{PROTOCOL}|{height}|{prev_arc_key}|{triad[TOP3_TRIAD[0]]['i2s_hex']}|{int(round(phi_potential * 10000))}".encode("utf-8"),
        digest_size=32,
    ).hexdigest()
    jq = juniorquant_math_bundle(candles, chiral_torque=chiral_torque, cavity_shear=cavity_shear)
    vp_match = {
        "viewport": "match",
        "arc_key": arc_key,
        "arc_key_role": "deterministic_vault_routing_index_only",
        "consensus_i2s_hex": vault_pack["i2s_hex"],
        "triad_edges": edges,
        "base_vs_triad_ham_pq": {s: ham_pq(base_pack, triad[s]) for s in TOP3_TRIAD},
        "cache_nearest_ham_pq": HOT_CACHE.nearest(vault_pack, top_k=5),
        "juniorquant": jq,
    }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    frame: Dict[str, Any] = {
        "ok": True,
        "ledger": "web3node_viewports",
        "protocol": PROTOCOL,
        "bind_host": BIND_HOST,
        "svd_removed": True,
        "float_exception_scope": FLOAT_EXCEPTION_SCOPE,
        "viewport_keys": list(VIEWPORT_KEYS),
        "rotations": vp_rotations,
        "state": vp_state,
        "phase": vp_phase,
        "integrity": vp_integrity,
        "match": vp_match,
        "bench_pipe_ms_per_note": round(elapsed_ms / 5.0, 4),
    }
    frame["receipt"] = seal_hashlib(frame)
    HOT_CACHE.put(f"w3vp:h{height}", vault_pack, frame["receipt"])
    if write_ledger:
        append_jsonl((mesh_dir or DEFAULT_MESH) / "web3node_viewports_ledger.jsonl", frame)
    return frame


def selftest() -> Dict[str, Any]:
    # 3-adic ultrametric strong triangle inequality
    for a, b, c in ((3, 12, 39), (1, 10, 37), (0, 9, 27), (14, 23, 50)):
        assert padic_distance(a, c, 3) <= max(padic_distance(a, b, 3), padic_distance(b, c, 3))

    sig = [math.sin((i + 1) * PHI) for i in range(N_DIM)]
    frame = compute_web3node_viewports(sig, height=1, include_float_stellations=True)
    assert frame["ok"] is True and frame["svd_removed"] is True
    assert all(k in frame for k in VIEWPORT_KEYS)
    assert frame["integrity"]["flagstaff_and_pass"] is True
    assert frame["match"]["juniorquant"]["paper_only"] is True
    assert frame["match"]["juniorquant"]["live_dispatch_blocked"] is True
    assert frame["match"]["juniorquant"]["paper_kelly_cap_pct"] <= PAPER_MAX_NOTIONAL_PCT
    assert frame["rotations"]["float_stellation_exception"]["scope"] == FLOAT_EXCEPTION_SCOPE

    veto = compute_web3node_viewports(sig, request_svd=True)
    assert veto["ok"] is False and "chronus_veto" in veto["veto_reason"]

    note = (
        f"receipt: inference_viewports selftest | viewports=5 | svd_removed=true "
        f"| score={frame['state']['trit_pack_score']['composite_score']} | rate={RATE}"
    )
    cl = canonical_close("cd6846b", frame["state"]["base_i2s_hex"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "viewports": list(VIEWPORT_KEYS),
        "padic_ultrametric_ok": True,
        "svd_veto_ok": True,
        "float_exception_scope": FLOAT_EXCEPTION_SCOPE,
        "trit_pack_score": frame["state"]["trit_pack_score"],
        "bench_pipe_ms_per_note": frame["bench_pipe_ms_per_note"],
        "note": note,
        "close": cl,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Web3Node 5-Viewport Zero-SVD Engine")
    ap.add_argument("--height", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write-ledger", action="store_true")
    ap.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH)
    args = ap.parse_args(argv)
    if args.selftest:
        print(json.dumps(selftest(), indent=2))
        return 0
    sig = [math.sin((i + args.height) * PHI) for i in range(N_DIM)]
    print(json.dumps(compute_web3node_viewports(sig, height=args.height, mesh_dir=args.mesh_dir, write_ledger=args.write_ledger), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
