#!/usr/bin/env python3
"""Advance the JuniorOS overlay named item from docs/ROADMAP.md / BETA_TO_OS.

Named item: JuniorOS overlay — local LLM suite + JuniorOS overlay + AIE.
Source of truth: cloudcover95/JuniorLLM (docs/BETA_TO_OS.md, rails/linux/).

Uses the existing path: opt-in, AntiCon, one trit pack, base rate 0.05,
pool held, mint false, socket false. No model pull. No UE boot.
Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Dated 20261129.
"""
from __future__ import annotations

import hashlib
import json
import sys

RATE = 0.05
OPT_IN = True
ANTICON = True
POOL = "held"
MINT = False
SOCKET = False
UE5_LAUNCH = False
MODEL_PULL = False
RATE_POLL = False
ITEM = (
    "JuniorOS overlay — local LLM suite + JuniorOS overlay + AIE. "
    "Source of truth cloudcover95/JuniorLLM docs/BETA_TO_OS.md rails/linux/."
)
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
    body = f"{prev}|{text}|{RATE}".encode() + PACK
    return hashlib.sha256(body).hexdigest()[:16]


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
    return {"ok": not bad, "reject": bad}


def advance_junioros_overlay_named_20261129() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "JuniorOS overlay (ROADMAP / BETA_TO_OS)",
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "hash": tip,
        "trit_pack": list(TRIT_PACK),
        "advanced": ac["ok"],
        "note": "JuniorOS overlay advance; path held at rate 0.05; opt-in AntiCon one trit pack; no model pull no UE boot no rate poll; no wrap of path/chain_record/record_block",
    }


if __name__ == "__main__":
    out = advance_junioros_overlay_named_20261129()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["advanced"] else 1)
