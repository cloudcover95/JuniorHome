#!/usr/bin/env python3
# Protocol: goldend-osai-omega/1
"""Trit pack score, filter, compile. Desktop tokens from ui/desktop.html."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from typing import Any

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"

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
    abs_sorted = sorted(abs(v) for v in vals)
    tau = abs_sorted[max(0, int(0.95 * (len(abs_sorted) - 1)))] or 1.0
    clipped = [min(max(v, -tau), tau) for v in vals]
    gamma = (sum(abs(v) for v in clipped) / len(clipped)) or 1.0
    trits = []
    for v in clipped:
        q = round(v / gamma)
        trits.append(1 if q > 0 else (-1 if q < 0 else 0))
    bits = 0
    for t in trits:
        bits = (bits << 2) | (t + 1)
    nz = sum(t != 0 for t in trits)
    energy = nz / len(trits)
    return {
        "gamma": round(gamma, 6),
        "trits": trits,
        "i2s_hex": format(bits, "x"),
        "n": len(trits),
        "energy": round(energy, 4),
        "mode": "raw",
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


def execute(domain: str = "land", force_l0: bool = False) -> dict[str, Any]:
    rows = [[float(i), float(-i), 0.0, float(i % 5 - 2)] for i in range(40)]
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
            # L1 must match the L0 score of the same rows. Recompute energy via numpy and compare counts.
            nz = []
            for row in a:
                tau = float(np.sort(np.abs(row))[max(0, int(0.95 * (len(row) - 1)))]) or 1.0
                clipped = np.clip(row, -tau, tau)
                gamma = float(np.mean(np.abs(clipped))) or 1.0
                q = np.rint(clipped / gamma).astype(int)
                trits = [1 if v > 0 else (-1 if v < 0 else 0) for v in q]
                energy = sum(t != 0 for t in trits) / len(trits)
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
    digest = hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()[:16]
    note = f"trit_score {domain} layer={layer} kept={len(kept)}/{len(rows)}"
    close = hashlib.sha256(f"{PROTOCOL}|{RATE}|{note}|{digest}".encode()).hexdigest()[:16]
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
        "total": len(rows),
        "ms": round(ms, 3),
        "desktop": payload,
        "host_arch": platform.machine(),
        "watts_measured": False,
        "note": note,
        "close": close,
    }


def selftest() -> dict[str, Any]:
    land = execute("land")
    sea = execute("sea")
    assert land["c_kernel"] is False
    assert land["desktop"]["accent"] == DESKTOP["gold"]
    assert sea["desktop"]["accent"] == DESKTOP["sea_violet"]
    assert land["model_pull"] is False
    forced = execute("land", force_l0=True)
    assert forced["layer_used"] == "L0"
    return {"ok": True, "selftest": "PASS", "land": land["close"], "sea": sea["close"]}


if __name__ == "__main__":
    print(json.dumps(selftest(), indent=2))
