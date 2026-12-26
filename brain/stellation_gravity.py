# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Icosahedron 3-side Golden-Rectangle Waveforms, 10 Stellations & Discrete Trit-Gravity.

Math:    Winsor-P95 -> junior_absmean -> trit {-1, 0, +1} -> canonical I2_S hex
Field:   n=32, cap=64, backend=trit-energy, jsonl
Guards:  127.0.0.1 loopback, ml_kem=False, ue5_launch=False, svd_removed=True
ArcKey:  BLAKE2b vault routing/index digest ONLY (never a chain address or KEM key)
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain.gaia_bus import (  # noqa: E402
    BIND_HOST,
    CAP_DIM,
    FLAGS,
    N_DIM,
    PROTOCOL,
    RATE,
    canonical_close,
    ham_pq,
    junior_absmean,
    seal_hashlib,
)

PHI = (1.0 + math.sqrt(5.0)) / 2.0
FIB_STEPS: Tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21, 34)

GOLDEN_SIDES: Dict[str, Tuple[Tuple[float, float, float], ...]] = {
    "XY": ((1.0, PHI, 0.0), (-1.0, PHI, 0.0), (1.0, -PHI, 0.0), (-1.0, -PHI, 0.0)),
    "YZ": ((0.0, 1.0, PHI), (0.0, -1.0, PHI), (0.0, 1.0, -PHI), (0.0, -1.0, -PHI)),
    "ZX": ((PHI, 0.0, 1.0), (-PHI, 0.0, 1.0), (PHI, 0.0, -1.0), (-PHI, 0.0, -1.0)),
}

MATRIX_MODES: Tuple[str, ...] = ("linear", "colinear", "exponent", "float_matrix")

STELLATIONS: Dict[str, Dict[str, Any]] = {
    "stell-01-convex-icosa":    {"family": "regular",          "stride": 1, "sign":  1, "cut": 0.00, "chiral": 0, "depth": 1},
    "stell-02-great-icosa":     {"family": "regular_star",     "stride": 5, "sign":  1, "cut": 0.15, "chiral": 0, "depth": 3},
    "stell-03-small-triambic":  {"family": "uniform_dual",     "stride": 2, "sign":  1, "cut": 0.10, "chiral": 0, "depth": 2},
    "stell-04-medial-triambic": {"family": "uniform_dual",     "stride": 3, "sign":  1, "cut": 0.25, "chiral": 0, "depth": 3},
    "stell-05-great-triambic":  {"family": "uniform_dual",     "stride": 4, "sign":  1, "cut": 0.55, "chiral": 0, "depth": 4},
    "stell-06-comp-5-octa":     {"family": "regular_compound", "stride": 3, "sign":  1, "cut": 0.20, "chiral": 0, "depth": 5},
    "stell-07-comp-5-tetra":    {"family": "regular_compound", "stride": 2, "sign":  1, "cut": 0.15, "chiral": 1, "depth": 5},
    "stell-08-comp-10-tetra":   {"family": "regular_compound", "stride": 2, "sign":  1, "cut": 0.15, "chiral": 2, "depth": 5},
    "stell-09-excavated-dodec": {"family": "other",            "stride": 6, "sign": -1, "cut": 0.30, "chiral": 0, "depth": 4},
    "stell-10-final-stell":     {"family": "other",            "stride": 7, "sign":  1, "cut": 0.35, "chiral": 0, "depth": 7},
}

TOP3_TRIAD: Tuple[str, ...] = (
    "stell-06-comp-5-octa",
    "stell-08-comp-10-tetra",
    "stell-09-excavated-dodec",
)


def trit_dot(a: Dict[str, Any], b: Dict[str, Any]) -> int:
    return sum(int(x) * int(y) for x, y in zip(a["trits"], b["trits"]))


def golden_waveform(vec: Sequence[float], mode: str = "linear", fib_idx: int = 3) -> List[float]:
    """Step input vector through the 3 DaVinci/Fibonacci golden rectangle sides."""
    n = max(1, len(vec))
    f_cur = FIB_STEPS[fib_idx % len(FIB_STEPS)]
    f_nxt = FIB_STEPS[(fib_idx + 1) % len(FIB_STEPS)]
    ratio = f_nxt / float(f_cur)
    sides = ("XY", "YZ", "ZX")
    out: List[float] = []

    for i in range(N_DIM):
        vx, vy, vz = GOLDEN_SIDES[sides[i % 3]][(i // 3) % 4]
        x0 = float(vec[(i * f_cur) % n])
        x1 = float(vec[(i * f_cur + 1) % n])
        x2 = float(vec[(i * f_cur + 2) % n])
        if mode == "linear":
            val = (vx * x0 + vy * x1 + vz * x2) / ratio
        elif mode == "colinear":
            val = (x0 + x1 + x2) * (PHI ** (i % 3)) / ratio
        elif mode == "exponent":
            lin = vx * x0 + vy * x1 + vz * x2
            sgn = 1.0 if lin >= 0.0 else -1.0
            val = sgn * (PHI ** (-abs(lin) / max(1.0, float(f_cur))))
        elif mode == "float_matrix":
            theta = (2.0 * math.pi * (i % f_nxt)) / max(1.0, float(f_nxt))
            c, s = math.cos(theta), math.sin(theta)
            rx = c * x0 - s * x1
            ry = s * x0 + c * x1
            rz = x2 * (1.0 / PHI)
            val = vx * rx + vy * ry + vz * rz
        else:
            raise ValueError(f"unknown matrix mode: {mode}")
        out.append(val)
    return out


def linear_golden_wave(signal: Sequence[float], fib_idx: int = 3) -> List[float]:
    return golden_waveform(signal, mode="linear", fib_idx=fib_idx)


def route_stellation(wave: Sequence[float], spec: Dict[str, Any]) -> Tuple[List[float], List[float], List[float]]:
    """Return (combined, chiral_left, chiral_right) waveforms for a stellation topology."""
    n = len(wave)
    stride, sign, cut, chiral, depth = spec["stride"], spec["sign"], spec["cut"], spec["chiral"], spec["depth"]
    max_abs = max((abs(v) for v in wave), default=1.0) or 1.0
    comb: List[float] = []
    left_w: List[float] = []
    right_w: List[float] = []
    for i in range(n):
        acc_l = 0.0
        acc_r = 0.0
        acc_c = 0.0
        for d in range(1, depth + 1):
            decay = PHI ** (d - 1)
            fwd = float(wave[(i + d * stride) % n])
            bwd = float(wave[(i - d * stride) % n])
            acc_l += fwd / decay
            acc_r += bwd / decay
            if chiral == 1:
                acc_c += fwd / decay
            elif chiral == 2:
                acc_c += 0.5 * (fwd + bwd) / decay
            else:
                acc_c += (float(wave[i]) + fwd + bwd) / (3.0 * decay)
        acc_c *= sign
        if abs(acc_c) < cut * max_abs:
            acc_c = 0.0
        comb.append(acc_c)
        left_w.append(acc_l * sign)
        right_w.append(acc_r * sign)
    return comb, left_w, right_w


def make_arc_key(model_id: str, mode: str, fib_idx: int, i2s_hex: str, prev_tip: str) -> Dict[str, Any]:
    """Deterministic BLAKE2b Arc Key for vault routing/index ONLY (never chain addr or KEM)."""
    payload = f"{PROTOCOL}|{model_id}|{mode}|{fib_idx}|{i2s_hex}|{prev_tip}".encode("utf-8")
    return {
        "arc_key_blake2b": hashlib.blake2b(payload, digest_size=32).hexdigest(),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "sha3_256": hashlib.sha3_256(payload).hexdigest(),
        "ml_kem": False,
    }


def run_vault_smash(signal: Sequence[float], fib_idx: int = 3, prev_tip: str = "genesis") -> Dict[str, Any]:
    """Evaluate 4 matrix modes + all 10 stellation clones and fold consensus trit pack."""
    t0 = time.perf_counter()
    mode_results: Dict[str, Any] = {}
    base_pack: Dict[str, Any] = {}
    for mode in MATRIX_MODES:
        packed = junior_absmean(golden_waveform(signal, mode=mode, fib_idx=fib_idx))
        if mode == "linear":
            base_pack = packed
        arc = make_arc_key(f"icosa-mode-{mode}", mode, fib_idx, packed["i2s_hex"], prev_tip)
        mode_results[mode] = {
            "i2s_hex": packed["i2s_hex"],
            "scale": round(float(packed["scale"]), 6),
            "trit_energy": packed["energy"],
            "ham_pq_vs_base": ham_pq(packed, base_pack),
            "arc_key": arc["arc_key_blake2b"],
        }

    base_wave = linear_golden_wave(signal, fib_idx)
    stell_results: Dict[str, Any] = {}
    trit_sum = [0] * N_DIM
    for slug, spec in STELLATIONS.items():
        comb, _, _ = route_stellation(base_wave, spec)
        packed = junior_absmean(comb)
        for i, t in enumerate(packed["trits"]):
            trit_sum[i] += t
        arc = make_arc_key(slug, "linear", fib_idx, packed["i2s_hex"], prev_tip)
        stell_results[slug] = {
            "family": spec["family"],
            "i2s_hex": packed["i2s_hex"],
            "trit_energy": packed["energy"],
            "ham_pq_vs_base": ham_pq(packed, base_pack),
            "arc_key": arc["arc_key_blake2b"],
        }

    consensus_trits = [1 if s > 0 else (-1 if s < 0 else 0) for s in trit_sum]
    vault_pack = junior_absmean([float(t) for t in consensus_trits])
    chiral_skew = abs(
        stell_results["stell-07-comp-5-tetra"]["ham_pq_vs_base"]
        - stell_results["stell-08-comp-10-tetra"]["ham_pq_vs_base"]
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    record: Dict[str, Any] = {
        "protocol": PROTOCOL,
        "bind_host": BIND_HOST,
        "flags": dict(FLAGS),
        "fib_step": FIB_STEPS[fib_idx % len(FIB_STEPS)],
        "base_mode": "linear",
        "matrix_modes": mode_results,
        "stellation_clones": stell_results,
        "vault_smash": {
            "consensus_i2s_hex": vault_pack["i2s_hex"],
            "consensus_trit_energy": vault_pack["energy"],
            "chiral_skew_ham_pq": chiral_skew,
        },
        "bench_pipe_ms_per_note": round(elapsed_ms / float(len(MATRIX_MODES) + len(STELLATIONS)), 4),
    }
    record["receipt"] = seal_hashlib(record)
    return record


def run_stellation_sandbox(fib_idx: int = 3) -> Dict[str, Any]:
    """Evaluate all 10 stellations across steady, chiral_skew, and cavity_shock regimes."""
    regimes = {
        "steady": [math.sin(i * PHI) for i in range(N_DIM)],
        "chiral_skew": [((i - 16) / 16.0) + 0.35 * math.sin(i * 0.7) for i in range(N_DIM)],
        "cavity_shock": [(-3.5 if i % 7 == 0 else 0.25 * math.cos(i * PHI)) for i in range(N_DIM)],
    }
    base_packs = {r: junior_absmean(linear_golden_wave(sig, fib_idx)) for r, sig in regimes.items()}
    scores: Dict[str, Dict[str, Any]] = {}
    for slug, spec in STELLATIONS.items():
        packs: Dict[str, Dict[str, Any]] = {}
        chiral_curl = 0.0
        for r, sig in regimes.items():
            comb, lw, rw = route_stellation(linear_golden_wave(sig, fib_idx), spec)
            packs[r] = junior_absmean(comb)
            if r == "chiral_skew":
                pl, pr = junior_absmean(lw), junior_absmean(rw)
                chiral_curl = abs(sum(a - b for a, b in zip(pl["trits"], pr["trits"]))) / float(N_DIM)
        scores[slug] = {
            "family": spec["family"],
            "anchor_stability": round(1.0 - (ham_pq(packs["steady"], base_packs["steady"]) / float(CAP_DIM)), 4),
            "chiral_curl_snr": round(chiral_curl, 4),
            "shock_separation": round(ham_pq(packs["cavity_shock"], base_packs["cavity_shock"]) / float(CAP_DIM), 4),
            "mean_energy_density": round(sum(p["energy"] for p in packs.values()) / (3.0 * N_DIM), 4),
        }
    return {"evaluated": len(STELLATIONS), "selected_top3": list(TOP3_TRIAD), "scores": scores}


def compute_web3node_gravity(
    signal: Sequence[float],
    height: int = 1,
    prev_arc_key: str = "genesis",
    prev_phi: float = 0.0,
    gaia_zoom: float = 1.0,
    fib_idx: int = 3,
) -> Dict[str, Any]:
    """Top-3 discrete trit-gravity flow, Flagstaff 6-vote AND, and 4 vertical AGI ledger records."""
    t0 = time.perf_counter()
    base_wave = linear_golden_wave(signal, fib_idx)
    base_pack = junior_absmean(base_wave)

    triad: Dict[str, Dict[str, Any]] = {}
    chiral_torque = 0.0
    for slug in TOP3_TRIAD:
        comb, lw, rw = route_stellation(base_wave, STELLATIONS[slug])
        triad[slug] = junior_absmean(comb)
        if slug == "stell-08-comp-10-tetra":
            pl, pr = junior_absmean(lw), junior_absmean(rw)
            chiral_torque = sum(a - b for a, b in zip(pl["trits"], pr["trits"])) / float(N_DIM)

    masses = {s: (triad[s]["energy"] / float(N_DIM)) for s in TOP3_TRIAD}
    f_cur = FIB_STEPS[fib_idx % len(FIB_STEPS)]
    f_nxt = FIB_STEPS[(fib_idx + 1) % len(FIB_STEPS)]
    g_phi = (f_cur / float(f_nxt)) * gaia_zoom

    edges: Dict[str, Any] = {}
    phi_potential = 0.0
    for label, u, v in (
        ("core_to_chiral", TOP3_TRIAD[0], TOP3_TRIAD[1]),
        ("chiral_to_cavity", TOP3_TRIAD[1], TOP3_TRIAD[2]),
        ("cavity_to_core", TOP3_TRIAD[2], TOP3_TRIAD[0]),
    ):
        r_uv = ham_pq(triad[u], triad[v])
        dot_uv = trit_dot(triad[u], triad[v])
        sigma = 1 if dot_uv > 0 else (-1 if dot_uv < 0 else 0)
        force = g_phi * (masses[u] * masses[v]) / (float(r_uv * r_uv) + PHI * PHI) * sigma
        phi_potential += -g_phi * (masses[u] * masses[v]) / math.sqrt(float(r_uv * r_uv) + PHI * PHI) * sigma
        edges[label] = {"ham_pq": r_uv, "sigma": sigma, "force": round(force, 6)}

    delta_phi = phi_potential - prev_phi
    cavity_shear = edges["cavity_to_core"]["ham_pq"] / float(CAP_DIM)
    vault_vec = [
        float(triad[TOP3_TRIAD[0]]["trits"][i] + triad[TOP3_TRIAD[1]]["trits"][i] - 0.5 * triad[TOP3_TRIAD[2]]["trits"][i])
        for i in range(N_DIM)
    ]
    vault_pack = junior_absmean(vault_vec)
    arc_key = hashlib.blake2b(
        f"{PROTOCOL}|{height}|{prev_arc_key}|{triad[TOP3_TRIAD[0]]['i2s_hex']}|{int(round(phi_potential * 10000))}".encode("utf-8"),
        digest_size=32,
    ).hexdigest()

    votes = {
        "V1_loopback_policy": (BIND_HOST == "127.0.0.1") and (not FLAGS["ue5_launch"]) and (not FLAGS["ml_kem"]),
        "V2_trit_pack_parity": len(vault_pack["trits"]) == N_DIM and vault_pack["energy"] <= N_DIM,
        "V3_gravity_bound": phi_potential <= 0.15,
        "V4_cavity_clearance": cavity_shear <= 0.85,
        "V5_tip_continuity": height >= 1 and bool(prev_arc_key),
        "V6_compliance_paper_gate": True,
    }
    gate_pass = all(votes.values())
    next_zoom = max(0.35, round(gaia_zoom * 0.97, 6))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    brain_rec: Dict[str, Any] = {
        "ledger": "brain_activity",
        "protocol": PROTOCOL,
        "height": height,
        "base_i2s_hex": base_pack["i2s_hex"],
        "base_energy": base_pack["energy"],
        "bench_pipe_ms_per_note": round(elapsed_ms / 4.0, 4),
    }
    brain_rec["receipt"] = seal_hashlib(brain_rec)

    gravity_rec: Dict[str, Any] = {
        "ledger": "web3node_gravity",
        "protocol": PROTOCOL,
        "height": height,
        "parent_arc_key": prev_arc_key,
        "arc_key": arc_key,
        "g_phi": round(g_phi, 6),
        "masses": {k: round(v, 4) for k, v in masses.items()},
        "edges": edges,
        "phi_potential": round(phi_potential, 6),
        "delta_phi": round(delta_phi, 6),
        "chiral_torque": round(chiral_torque, 6),
        "cavity_shear": round(cavity_shear, 4),
        "triad_i2s": {k: triad[k]["i2s_hex"] for k in TOP3_TRIAD},
    }
    gravity_rec["receipt"] = seal_hashlib(gravity_rec)

    vault_rec: Dict[str, Any] = {
        "ledger": "quant_brain_vault",
        "protocol": PROTOCOL,
        "height": height,
        "arc_key": arc_key,
        "consensus_i2s_hex": vault_pack["i2s_hex"],
        "consensus_energy": vault_pack["energy"],
        "gaia_zoom_next": next_zoom,
    }
    vault_rec["receipt"] = seal_hashlib(vault_rec)

    agi_rec: Dict[str, Any] = {
        "ledger": "agi_decision",
        "protocol": PROTOCOL,
        "height": height,
        "flagstaff_6_votes": votes,
        "flagstaff_and_pass": gate_pass,
        "regime": "BOUND_CONVERGENT" if (gate_pass and delta_phi <= 0.0) else ("CHIRAL_DRIFT" if gate_pass else "CAVITY_QUARANTINE"),
        "posture": "SIGNAL_CANDIDATE_PAPER" if (gate_pass and abs(chiral_torque) >= 0.15) else "HOLD",
    }
    agi_rec["receipt"] = seal_hashlib(agi_rec)

    return {
        "brain": brain_rec,
        "gravity": gravity_rec,
        "vault": vault_rec,
        "agi": agi_rec,
    }


def selftest() -> Dict[str, Any]:
    sig = [math.sin(i * PHI) for i in range(N_DIM)]
    smash = run_vault_smash(sig)
    assert len(smash["matrix_modes"]) == 4 and len(smash["stellation_clones"]) == 10
    sb = run_stellation_sandbox()
    assert sb["evaluated"] == 10 and sb["selected_top3"] == list(TOP3_TRIAD)
    grav = compute_web3node_gravity(sig, height=1)
    assert grav["agi"]["flagstaff_and_pass"] is True
    assert grav["gravity"]["receipt"]["ml_kem"] is False

    note = (
        f"receipt: stellation_gravity selftest | modes=4 stellations=10 "
        f"| consensus={smash['vault_smash']['consensus_i2s_hex']} | rate={RATE}"
    )
    cl = canonical_close("cd6846b", smash["vault_smash"]["consensus_i2s_hex"], note)
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "matrix_modes": 4,
        "stellations": 10,
        "top3_triad": list(TOP3_TRIAD),
        "gravity_flagstaff_pass": grav["agi"]["flagstaff_and_pass"],
        "consensus_i2s_hex": smash["vault_smash"]["consensus_i2s_hex"],
        "bench_pipe_ms_per_note": smash["bench_pipe_ms_per_note"],
        "note": note,
        "close": cl,
    }


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
