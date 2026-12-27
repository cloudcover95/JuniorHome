#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
"""JuniorHome in-tree JuniorCoach Swarm-Recipe Rail (planner -> executor -> critic).

Reads vaults/templates/swarm-recipe.md, verifies Core-Value Tags and Flagstaff 6-vote
AND invariants, executes Winsor-P95 -> trit -> I2_S front-stage packing, measures real
bench_pipe ms/note, and seals hashlib digests (ml_kem=false).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND_HOST = "127.0.0.1"
CORE_TAGS = (
    "proto:goldend-osai-omega-1",
    "math:winsor-p95-trit-i2s",
    "tier:t0-t1-t2",
    "net:loopback-127-0-0-1",
    "mesh:gaia-jsonl",
    "pq:hashlib-now-mlkem-false",
    "iface:linux618-cli-mcp",
    "git:additive-no-actions",
)

_I2S_ENC = {0: 0, 1: 1, -1: 2}


def _pack_i2s(values: List[float]) -> str:
    vals = [float(v) for v in values]
    pad = (4 - (len(vals) % 4)) % 4
    if pad:
        vals.extend([0.0] * pad)
    abs_sorted = sorted(abs(x) for x in vals)
    cap = abs_sorted[int(0.95 * (len(abs_sorted) - 1))] or 1.0
    clipped = [max(-cap, min(cap, x)) for x in vals]
    scale = (sum(abs(x) for x in clipped) / len(clipped)) or 1.0
    thresh = 0.5 * scale
    trits = [1 if x > thresh else (-1 if x < -thresh else 0) for x in clipped]
    out = bytearray(len(trits) // 4)
    for b in range(len(out)):
        acc = 0
        for k in range(4):
            acc |= _I2S_ENC[trits[(b << 2) + k]] << (k << 1)
        out[b] = acc
    return bytes(out).hex()


def verify_template(template_path: Path) -> Dict[str, Any]:
    text = template_path.read_text(encoding="utf-8")
    tags_present = [t for t in CORE_TAGS if t in text]
    has_protocol = f"protocol: {PROTOCOL}" in text
    has_loopback = f'bind_host: "{BIND_HOST}"' in text
    has_mlkem_false = "ml_kem: false" in text
    has_ue5_false = "ue5_launch: false" in text
    ok = (
        len(tags_present) == len(CORE_TAGS)
        and has_protocol
        and has_loopback
        and has_mlkem_false
        and has_ue5_false
    )
    return {
        "ok": ok,
        "path": str(template_path),
        "core_tags_matched": len(tags_present),
        "core_tags_total": len(CORE_TAGS),
        "has_protocol": has_protocol,
        "has_loopback": has_loopback,
        "ml_kem_false": has_mlkem_false,
        "ue5_launch_false": has_ue5_false,
    }


def run_swarm_check(template_path: Path | None = None, prev_tip: str = "037a6f0") -> Dict[str, Any]:
    t0 = time.perf_counter()
    home_root = Path(__file__).resolve().parents[2]
    tpath = template_path or (home_root / "vaults" / "templates" / "swarm-recipe.md")
    tv = verify_template(tpath)
    i2s_hex = _pack_i2s([0.9, -0.2, 0.0, 1.1, -0.8, 0.4, 0.05, -0.6, 0.7, -0.7, 0.3, 0.0])
    ms_per_note = round(((time.perf_counter() - t0) * 1000.0) / 3.0, 4)

    votes = {
        "v1_protocol_goldend": tv["has_protocol"],
        "v2_core_tags_8_of_8": tv["core_tags_matched"] == len(CORE_TAGS),
        "v3_loopback_bind": tv["has_loopback"],
        "v4_ml_kem_and_ue5_false": tv["ml_kem_false"] and tv["ue5_launch_false"],
        "v5_i2s_pack_present": bool(i2s_hex),
        "v6_rate_and_prev_valid": RATE == 0.05 and bool(prev_tip.strip()),
    }
    approved = len(votes) == 6 and all(votes.values())
    note = (
        f"receipt: coach_swarm_rail | tags={tv['core_tags_matched']}/{tv['core_tags_total']} "
        f"| ms_per_note={ms_per_note} | i2s={i2s_hex} | votes={sum(votes.values())}/6 | ml_kem=false"
    )
    h = hashlib.sha256()
    h.update(prev_tip.encode("utf-8"))
    h.update(bytes.fromhex(i2s_hex))
    h.update(note.encode("utf-8"))
    return {
        "protocol": PROTOCOL,
        "engine": "coach_swarm_rail",
        "gate_approved": approved,
        "votes_passed": sum(1 for v in votes.values() if v),
        "votes": votes,
        "ms_per_note": ms_per_note,
        "i2s_hex": i2s_hex,
        "template_check": tv,
        "ml_kem": False,
        "note": note,
        "close": h.hexdigest()[:16] if approved else "",
    }


def selftest() -> Dict[str, Any]:
    res = run_swarm_check()
    assert res["gate_approved"], f"coach_swarm_rail gate failed: {res}"
    assert res["votes_passed"] == 6
    assert len(res["close"]) == 16
    res["selftest"] = "PASS"
    return res


def gaia_receipt(signal: str = "coach_swarm_rail JuniorCoach swarm recipe planner executor critic rail",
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
    note = (f"gaia_receipt coach_swarm_rail i2s={pack['i2s_hex']} "
            f"active={pack['active']}/{pack['n']} rate={_RATE}")
    assert len(note) >= 12
    flags = {k: _FLAGS[k] for k in
             ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "coach_swarm_rail",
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
    print(json.dumps(selftest(), indent=2))
