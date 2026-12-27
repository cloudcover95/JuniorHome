#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Trit pack score, filter, compile. Desktop tokens from ui/desktop.html.

Uses canonical Winsor-P95 I2_S quantization (0.5*gamma threshold, {0:0, +1:1, -1:2}
padded to 4 trits per byte, matching kernel/engines/fsd_drive_rail.py and trit_mcp T0/C11)
and canonical obsidian_ledger close chaining: sha256(prev || pack || note)[:16].
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from typing import Any

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
_I2S_ENC = {0: 0, 1: 1, -1: 2}

DESKTOP = {
    "bg": "#0c0f14",
    "text": "#dce3ec",
    "cyan": "#58c4dd",
    "maroon": "#8b2346",
    "gold": "#d4af37",
    "sea_purple": "#7c4dff",
    "sea_violet": "#b78cff",
    "sea_cyan": "#4fe3d0",
    "emerald": "#38c982",
    "amber": "#e2a44b",
}


def probe() -> dict[str, bool]:
    have = {"L0": True, "L1": False}
    try:
        import numpy  # noqa: F401
        have["L1"] = True
    except Exception:
        have["L1"] = False
    return have


def score(xs: list[float]) -> dict[str, Any]:
    vals = [float(v) for v in xs] or [0.0]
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
    nz = sum(t != 0 for t in trits)
    energy = nz / n_orig
    return {
        "gamma": round(gamma, 6),
        "trits": trits,
        "i2s_hex": bytes(packed).hex(),
        "n": n_orig,
        "energy": round(energy, 4),
        "mode": "canonical_winsor_p95_i2s",
    }


def filter_rows(rows: list[list[float]], lo: float = 0.15, hi: float = 0.85) -> list[dict[str, Any]]:
    kept = []
    for row in rows:
        s = score(row)
        if lo <= s["energy"] <= hi:
            kept.append(s)
    return kept


def compile_payload(domain: str, layer: str, kept: int, total: int, parity_ok: bool) -> dict[str, Any]:
    if domain == "sea":
        accent, fill = DESKTOP["sea_violet"], DESKTOP["sea_purple"]
        badge = "badge-purple"
    else:
        accent, fill = DESKTOP["gold"], DESKTOP["maroon"]
        badge = "badge-maroon"
    status = "pass" if parity_ok else "warn"
    status_hex = DESKTOP["emerald"] if parity_ok else DESKTOP["amber"]
    return {
        "domain": domain,
        "layer": layer,
        "kept": kept,
        "total": total,
        "accent": accent,
        "fill": fill,
        "badge": badge,
        "status": status,
        "status_hex": status_hex,
        "text": DESKTOP["text"],
        "bg": DESKTOP["bg"],
        "cyan": DESKTOP["cyan"],
    }


def _fixture_rows() -> list[list[float]]:
    """40 deterministic rows including low-energy (<0.15) and high-energy (>0.85) drop cases."""
    rows: list[list[float]] = []
    for i in range(40):
        if i % 13 == 0:
            rows.append([0.0, 0.0, 0.0, 0.0])  # energy 0.0 -> dropped (< 0.15)
        elif i % 13 == 12:
            rows.append([1.0, -1.0, 1.0, -1.0])  # energy 1.0 -> dropped (> 0.85)
        else:
            rows.append([float(i), float(-i), 0.0, float(i % 5 - 2)])
    return rows


def execute(domain: str = "land", force_l0: bool = False, prev: str = "0" * 16) -> dict[str, Any]:
    rows = _fixture_rows()
    t0 = time.perf_counter()
    kept = filter_rows(rows)
    ms = (time.perf_counter() - t0) * 1000
    layer = "L0"
    parity = {"checked": False, "exact": None}
    reason = None
    if not force_l0 and probe()["L1"]:
        try:
            import numpy as np
            a = np.asarray(rows, dtype=np.float64)
            nz = []
            for row in a:
                pad = (4 - (len(row) % 4)) % 4
                padded = np.pad(row, (0, pad)) if pad else row
                tau = float(np.sort(np.abs(padded))[max(0, int(0.95 * (len(padded) - 1)))]) or 1.0
                clipped = np.clip(padded, -tau, tau)
                gamma = float(np.mean(np.abs(clipped))) or 1.0
                thresh = 0.5 * gamma
                trits = [1 if v > thresh else (-1 if v < -thresh else 0) for v in clipped[: len(row)]]
                energy = sum(t != 0 for t in trits) / len(row)
                nz.append(round(energy, 4))
            l0_e = [s["energy"] for s in (score(r) for r in rows)]
            exact = nz == l0_e
            parity = {"checked": True, "exact": exact}
            if exact:
                layer = "L1"
            else:
                reason = "l1_parity_mismatch"
        except Exception as exc:
            reason = f"l1_error:{type(exc).__name__}"
            parity = {"checked": True, "exact": False}
    payload = compile_payload(domain, layer, len(kept), len(rows), parity.get("exact") is not False)
    pack_hex = "".join(r["i2s_hex"] for r in kept)
    note = f"trit_score {domain} layer={layer} kept={len(kept)}/{len(rows)}"
    close = hashlib.sha256((prev + pack_hex + note).encode("utf-8")).hexdigest()[:16]
    return {
        "ok": True,
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": BIND,
        "c_kernel": False,
        "domain": domain,
        "layer_used": layer,
        "fallback_reason": reason,
        "parity_vs_l0": parity,
        "kept": len(kept),
        "dropped": len(rows) - len(kept),
        "total": len(rows),
        "ms": round(ms, 3),
        "desktop": payload,
        "host_arch": platform.machine(),
        "watts_measured": False,
        "prev": prev,
        "pack": pack_hex,
        "note": note,
        "close": close,
    }


def horizon_score_filter(prev: str = "0" * 16) -> dict[str, Any]:
    """Read-only Pack 80 horizon trit-pack scoring, filtering & inference math receipt."""
    from kernel.bench import horizon_trit_math

    return horizon_trit_math.pack80_status(prev=prev)


def pack84_refined_filter_status(prev: str = "0" * 16) -> Dict[str, Any]:
    """Read-only additive Pack 81-84 refined filter rule & identity_v2 hook (existing Land/Sea closes untouched)."""
    from kernel.bench import horizon_trit_math

    return horizon_trit_math.pack84_status(prev=prev)


def selftest() -> dict[str, Any]:
    land = execute("land")
    sea = execute("sea")
    assert land["c_kernel"] is False
    assert land["desktop"]["accent"] == DESKTOP["gold"]
    assert sea["desktop"]["accent"] == DESKTOP["sea_violet"]
    assert land["model_pull"] is False
    assert 0 < land["kept"] < land["total"]
    forced = execute("land", force_l0=True)
    assert forced["layer_used"] == "L0"
    return {"ok": True, "selftest": "PASS", "kept": land["kept"], "total": land["total"], "land": land["close"], "sea": sea["close"]}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
