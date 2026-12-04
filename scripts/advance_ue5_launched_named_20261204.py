#!/usr/bin/env python3
"""Advance ROADMAP named item: UE5 launched.

Named item: UE5 launched — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. os_route.launch false until then.

Additive only. Does not wrap path.py, chain_record.py, or record_block.py.

Base rate 0.05. Pool held. mint false. socket false. No model pull. No UE boot.
Stdlib only. Opt-in, AntiCon, one trit pack. No rate poll.
JUNIOR_UE5 held false until watts>=80. Default FrameForge2D. os_route.launch false.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL_HELD = True
MINT = False
SOCKET = False
FETCH = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
JUNIOR_UE5 = False
WATTS_OK = False
DEFAULT_FRAMEFORGE2D = True
OS_ROUTE_LAUNCH = False
ROADMAP_ITEM = (
    "UE5 launched — JUNIOR_UE5=1 and watts>=80. Default FrameForge2D. "
    "os_route.launch false until then. (ROADMAP Order #5)"
)
GENESIS = "0" * 16
TRIT_PACK = (1, 0, -1, 1, 0, -1)

_ENC = {0: 0, 1: 1, -1: 2}


def pack(trits) -> bytes:
    acc = bits = 0
    out = bytearray()
    for t in trits:
        if t not in _ENC:
            raise ValueError("trit must be -1, 0 or 1")
        acc = (acc << 2) | _ENC[t]
        bits += 2
        if bits == 8:
            out.append(acc)
            acc = bits = 0
    if bits:
        out.append(acc << (8 - bits))
    return bytes(out)


PACK = pack(TRIT_PACK)


def close(prev: str, text: str) -> str:
    return hashlib.sha256(prev.encode() + PACK + text.encode()).hexdigest()[:16]


def anticon() -> dict:
    bad = []
    if not OPT_IN:
        bad.append("opt_in")
    if MINT:
        bad.append("mint")
    if SOCKET:
        bad.append("socket")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if JUNIOR_UE5:
        bad.append("junior_ue5")
    if WATTS_OK:
        bad.append("watts_ok")
    if not DEFAULT_FRAMEFORGE2D:
        bad.append("default_frameforge2d")
    if OS_ROUTE_LAUNCH:
        bad.append("os_route_launch")
    return {"ok": not bad, "reject": bad}


def advance() -> dict:
    ac = anticon()
    tip = close(GENESIS, ROADMAP_ITEM) if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "roadmap_item": ROADMAP_ITEM,
        "source": "docs/ROADMAP.md Order (do not skip) #5 — UE5 launched",
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool_held": POOL_HELD,
        "mint": MINT,
        "socket": SOCKET,
        "fetch": FETCH,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "junior_ue5": JUNIOR_UE5,
        "watts_ok": WATTS_OK,
        "default_frameforge2d": DEFAULT_FRAMEFORGE2D,
        "os_route_launch": OS_ROUTE_LAUNCH,
        "tip": tip,
        "trit_pack": list(TRIT_PACK),
        "advanced": ac["ok"],
        "note": "UE5 launched named; JUNIOR_UE5 held false until watts>=80; default FrameForge2D; os_route.launch false; no socket open; no model pull; no UE boot; no wrap of path/chain_record/record_block; dated 20261204",
    }


def self_check() -> dict:
    assert RATE == 0.05
    assert OPT_IN and ANTICON and POOL_HELD
    assert not (MINT or SOCKET or FETCH or UE5_LAUNCH or MODEL_PULL or RATE_POLL)
    assert not JUNIOR_UE5
    assert not WATTS_OK
    assert DEFAULT_FRAMEFORGE2D
    assert not OS_ROUTE_LAUNCH
    assert "UE5 launched" in ROADMAP_ITEM
    assert "JUNIOR_UE5=1" in ROADMAP_ITEM
    assert "watts>=80" in ROADMAP_ITEM
    assert "FrameForge2D" in ROADMAP_ITEM
    assert "os_route.launch false" in ROADMAP_ITEM
    out = advance()
    assert out["ok"] and out["advanced"] and out["tip"] and len(out["tip"]) == 16
    assert close(GENESIS, ROADMAP_ITEM) == out["tip"]
    return out


if __name__ == "__main__":
    try:
        result = self_check()
        print(json.dumps(result, indent=2))
        sys.exit(0)
    except AssertionError as e:
        print(json.dumps({"ok": False, "error": repr(e)}))
        sys.exit(1)
