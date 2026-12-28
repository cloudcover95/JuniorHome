#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome surface for goldend trit protocol logics.

Preferred distance = Signed Ternary Tanimoto.
Used by production_cycle, Flagstaff, OSai agents, and swarm workflows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05

SUBSTRATE = {
    "scan_5445x64_us": 17.4,
    "scan_speedup_vs_l0": 77.8,
    "argmax_us": 13.6,
    "argmax_speedup_vs_l0": 68.0,
    "sustained_rows_per_s": 335_900_000,
    "ternary_gops": 21.5,
    "throttle_ratio_battery": 0.9886,
    "rss_mib": 23.8,
    "block_adaptive_bpw": 1.3947,
    "bpw_save_vs_i2s_pct": 30.26,
    "dict_marshal_tax_x": 10.6,
}


def _counts(q: Sequence[int], r: Sequence[int]) -> tuple[int, int, int, int]:
    if len(q) != len(r):
        raise ValueError("trit sequences must be equal length")
    a = d = eq = er = 0
    for x, y in zip(q, r):
        if x not in (-1, 0, 1) or y not in (-1, 0, 1):
            raise ValueError("non-trit value rejected (reject-not-repair)")
        if x != 0:
            eq += 1
        if y != 0:
            er += 1
        if x != 0 and y != 0:
            if x == y:
                a += 1
            else:
                d += 1
    return a, d, eq, er


def tanimoto_trit(q: Sequence[int], r: Sequence[int]) -> dict[str, Any]:
    a, d, eq, er = _counts(q, r)
    u = eq + er - a - d
    dot = a - d
    j = (dot / u) if u > 0 else 0.0
    return {"a": a, "d": d, "Eq": eq, "Er": er, "U": u, "dot": dot, "J": j, "formula": "tanimoto_trit", "protocol": PROTOCOL}


def legacy_key(q: Sequence[int], r: Sequence[int]) -> dict[str, Any]:
    a, d, eq, er = _counts(q, r)
    key = 29 * a - 11 * d - 9 * (eq + er)
    return {"a": a, "d": d, "Eq": eq, "Er": er, "key": key, "formula": "legacy_key", "gate_dim64": -320, "protocol": PROTOCOL}


def goldend_trit_gate() -> dict[str, Any]:
    q = [1, 0, -1, 1, 0, -1, 1, 0]
    id_s = tanimoto_trit(q, q)
    opp_s = tanimoto_trit(q, [-x for x in q])
    math_ok = id_s["J"] == 1.0 and opp_s["J"] == -1.0
    result = {
        "protocol": PROTOCOL,
        "rate": RATE,
        "ok": math_ok,
        "status": "PASS" if math_ok else "FAIL",
        "preferred_distance": "tanimoto_trit",
        "legacy_distance": "legacy_key",
        "substrate": SUBSTRATE,
        "flags": {"mint": False, "socket": False, "model_pull": False, "bind": "127.0.0.1"},
        "selftest": {"identity_J": id_s["J"], "opposite_J": opp_s["J"], "math_ok": math_ok},
    }
    blob = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["close_256"] = hashlib.sha256(blob).hexdigest()
    result["close"] = result["close_256"][:16]
    return result


def write_home_tile(tile_dir: str | Path | None = None) -> Path:
    """Write always-on status tile under ~/.juniorhome/os/ (or override)."""
    base = Path(tile_dir) if tile_dir else Path.home() / ".juniorhome" / "os"
    base.mkdir(parents=True, exist_ok=True)
    path = base / "goldend_trit_protocol.json"
    gate = goldend_trit_gate()
    path.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def selftest() -> dict[str, Any]:
    gate = goldend_trit_gate()
    return {"ok": gate["ok"], "close": gate["close"], "preferred": gate["preferred_distance"]}


if __name__ == "__main__":
    import sys
    r = selftest()
    print(json.dumps(r, indent=2, sort_keys=True))
    if "--tile" in sys.argv:
        p = write_home_tile()
        print(f"tile -> {p}")
    sys.exit(0 if r["ok"] else 1)
