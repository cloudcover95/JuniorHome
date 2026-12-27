#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""Compressed Sovereign Omni SVD / TDA Manifold & Active-Inference FEP Engine.

Unifies:
  - SovereignOmniKernel (JC-SDK-CORE/src/jc_omni/sov_omni_kernal.py)
  - TDAMemoryMesh bit-drift (JuniorMemSys-Suite/junior_memsys_suite/core/tda_mesh.py)
  - FreeEnergyMinimizer (src/physiomanifold/recursive_feedback/active_inference.py)

Hard Invariants:
  - SVD Guard: full matrix SVD runs ONLY when JUNIOR_SVD=1 or full_svd=True.
  - Default mode: O(N) FieldCore (n=32, cap=64) Winsor-P95 -> trit {-1,0,+1} -> I2_S hex.
  - Zero cloud pulls, zero sockets, stdlib + optional numpy only.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
FIELDCORE_N = 32
FIELDCORE_CAP = 64

_I2S_ENC = {0: 0, 1: 1, -1: 2}


def junior_absmean_i2s(values: List[float]) -> Dict[str, Any]:
    """Winsor-P95 -> junior_absmean -> trit {-1,0,+1} -> canonical 2-bit I2_S hex."""
    vals = [float(v) for v in values]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    if not vals:
        return {"scale": 0.0, "trits": [], "active": 0, "i2s_hex": ""}
    abs_sorted = sorted(abs(x) for x in vals)
    cap = abs_sorted[int(0.95 * (len(abs_sorted) - 1))] or 1.0
    clipped = [max(-cap, min(cap, x)) for x in vals]
    scale = (sum(abs(x) for x in clipped) / len(clipped)) or 1.0
    thresh = 0.5 * scale
    trits = [1 if x > thresh else (-1 if x < -thresh else 0) for x in clipped]
    packed = bytearray(len(trits) // 4)
    active = 0
    for b in range(len(packed)):
        acc = 0
        for k in range(4):
            t = trits[(b << 2) + k]
            if t != 0:
                active += 1
            acc |= _I2S_ENC[t] << (k << 1)
        packed[b] = acc
    return {"scale": round(scale, 6), "trits": trits[: len(values)], "active": active, "i2s_hex": bytes(packed).hex()}


def compute_bit_drift(sig_a: List[int], sig_b: List[int]) -> float:
    """Normalized Hamming/trit drift between two discrete ternary signatures."""
    n = min(len(sig_a), len(sig_b))
    if n == 0:
        return 0.0
    diff = sum(1 for i in range(n) if sig_a[i] != sig_b[i])
    return round(diff / float(n), 6)


def fep_variational_loop(steps: int = 5, prior_energy: float = 0.42) -> List[Dict[str, Any]]:
    """Deterministic Variational Free Energy minimization trace (FEP Loop 1/N..N/N)."""
    trace: List[Dict[str, Any]] = []
    fe = float(prior_energy)
    for step in range(1, max(1, steps) + 1):
        decay = 0.55 if step < steps else 0.72
        fe = max(0.0012, fe * (1.0 - decay) + 0.0008 * math.sin(step * 1.1))
        trace.append(
            {
                "step": f"{step}/{steps}",
                "free_energy": round(fe, 6),
                "label": f"FEP Loop {step}/{steps} - Variational Free Energy: {fe:.6f}",
            }
        )
    return trace


def mesh_snapshot(
    n_nodes: int = 48,
    full_svd: bool = False,
    seed: int = 20261224,
) -> Dict[str, Any]:
    """Generate deterministic 3D topological node/edge mesh + I2_S signature + FEP trace.

    Executes matrix SVD strictly when full_svd=True or JUNIOR_SVD=1 is set in env.
    """
    n_nodes = max(12, min(FIELDCORE_CAP, int(n_nodes)))
    allow_svd = bool(full_svd) or (os.environ.get("JUNIOR_SVD") == "1")
    phi = (1.0 + math.sqrt(5.0)) / 2.0

    nodes: List[Dict[str, Any]] = []
    coords_flat: List[float] = []
    for i in range(n_nodes):
        # Golden-spiral shell with toroidal perturbation (deterministic, zero RNG drift)
        t = (i + 0.5) / float(n_nodes)
        theta = math.acos(1.0 - 2.0 * t)
        azimuth = 2.0 * math.pi * i / phi + (seed % 97) * 0.01
        shell = 0.52 + 0.48 * (0.5 + 0.5 * math.sin(i * 0.73))
        x = round(shell * math.sin(theta) * math.cos(azimuth), 4)
        y = round(shell * math.sin(theta) * math.sin(azimuth), 4)
        z = round(shell * math.cos(theta), 4)
        coords_flat.append(x * 0.6 + y * 0.3 + z * 0.1)
        nodes.append({"id": i, "x": x, "y": y, "z": z, "trit": 0})

    pack = junior_absmean_i2s(coords_flat)
    for i, node in enumerate(nodes):
        node["trit"] = pack["trits"][i]

    edges: List[Tuple[int, int]] = []
    seen = set()
    for i in range(n_nodes):
        dists: List[Tuple[float, int]] = []
        ni = nodes[i]
        for j in range(n_nodes):
            if i == j:
                continue
            nj = nodes[j]
            d2 = (ni["x"] - nj["x"]) ** 2 + (ni["y"] - nj["y"]) ** 2 + (ni["z"] - nj["z"]) ** 2
            dists.append((d2, j))
        dists.sort(key=lambda item: item[0])
        for _, nb in dists[:4]:
            key = (i, nb) if i < nb else (nb, i)
            if key not in seen:
                seen.add(key)
                edges.append(key)

    svd_info: Dict[str, Any] = {"executed": False, "guard": "JUNIOR_SVD=0 (O(N) FieldCore active)"}
    if allow_svd:
        try:
            import numpy as np
            mat = np.array([[n["x"], n["y"], n["z"]] for n in nodes], dtype=np.float32)
            mat = mat - np.mean(mat, axis=0, keepdims=True)
            _, svals, _ = np.linalg.svd(mat, full_matrices=False)
            total_var = float(np.sum(svals ** 2)) or 1.0
            retained = [round(float(s ** 2 / total_var), 5) for s in svals[:3]]
            svd_info = {
                "executed": True,
                "guard": "JUNIOR_SVD=1",
                "singular_values": [round(float(s), 5) for s in svals[:3]],
                "variance_ratio": retained,
            }
        except Exception as exc:
            svd_info = {"executed": False, "guard": f"svd_fallback:{type(exc).__name__}"}

    # Betti-0 (connected components) & Betti-1 (cycle rank = |E| - |V| + beta0)
    parent = list(range(n_nodes))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
    beta0 = len({_find(i) for i in range(n_nodes)})
    beta1 = max(0, len(edges) - n_nodes + beta0)

    baseline = [1 if i % 3 == 0 else (-1 if i % 3 == 1 else 0) for i in range(n_nodes)]
    drift = compute_bit_drift(pack["trits"], baseline)
    fep_trace = fep_variational_loop(steps=5, prior_energy=0.35 + 0.1 * drift)

    return {
        "protocol": PROTOCOL,
        "engine": "omni_svd_tda",
        "fieldcore": {"n": FIELDCORE_N, "cap": FIELDCORE_CAP, "backend": "trit-energy", "storage": "jsonl"},
        "n_nodes": n_nodes,
        "n_edges": len(edges),
        "betti": {"b0": beta0, "b1": beta1},
        "bit_drift": drift,
        "svd": svd_info,
        "i2s_hex": pack["i2s_hex"],
        "active_trits": pack["active"],
        "scale": pack["scale"],
        "nodes": nodes,
        "edges": [[u, v] for u, v in edges],
        "fep_trace": fep_trace,
    }


def selftest() -> Dict[str, Any]:
    snap = mesh_snapshot(n_nodes=32, full_svd=False)
    assert snap["n_nodes"] == 32
    assert snap["svd"]["executed"] is False
    assert snap["betti"]["b0"] == 1
    assert len(snap["fep_trace"]) == 5
    assert snap["i2s_hex"]
    note = (
        f"receipt: omni_svd_tda selftest | nodes={snap['n_nodes']} edges={snap['n_edges']} "
        f"| b0={snap['betti']['b0']} b1={snap['betti']['b1']} | svd_guarded=true | rate={RATE}"
    )
    h = hashlib.sha256()
    h.update(b"037a6f0")
    h.update(bytes.fromhex(snap["i2s_hex"]))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "selftest": "PASS",
        "n_nodes": snap["n_nodes"],
        "n_edges": snap["n_edges"],
        "betti": snap["betti"],
        "bit_drift": snap["bit_drift"],
        "svd_guarded": not snap["svd"]["executed"],
        "i2s_hex": snap["i2s_hex"],
        "note": note,
        "close": h.hexdigest()[:16],
    }


def gaia_receipt(signal: str = "omni_svd_tda sovereign omni fieldcore manifold engine",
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
    note = (f"gaia_receipt omni_svd_tda i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "omni_svd_tda",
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
    if "--selftest" in sys.argv:
        print(json.dumps(selftest(), indent=2))
    else:
        print(json.dumps(mesh_snapshot(), indent=2))
