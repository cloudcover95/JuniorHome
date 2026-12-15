#!/usr/bin/env python3
"""Advance named ROADMAP item: PAUSED automations.

Named item: PAUSED — 07:00, 13:00; Friday weekly `7716afb1` (merged into chief).

Uses the existing path: opt-in, AntiCon, one trit pack, base rate 0.05,
pool held, mint false, socket false. No model pull. No rate set by poll.
No UE boot. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Cap 1 file. Dated 20261215. Do not recreate paused slots.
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
BIND = "127.0.0.1"
PAUSED_0700 = True
PAUSED_1300 = True
FRIDAY_WEEKLY_MERGED = True
ITEM = (
    "ROADMAP PAUSED: 07:00, 13:00; Friday weekly 7716afb1 (merged into chief). "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md PAUSED"
ORDER = 0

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
    if BIND != "127.0.0.1":
        bad.append("bind")
    if not PAUSED_0700:
        bad.append("paused_0700")
    if not PAUSED_1300:
        bad.append("paused_1300")
    if not FRIDAY_WEEKLY_MERGED:
        bad.append("friday_weekly_merged")
    return {"ok": not bad, "reject": bad}


def advance() -> dict:
    ac = anticon()
    tip = hashlib.sha256(
        f"{ITEM}|{RATE}|{POOL}".encode() + PACK
    ).hexdigest()[:16] if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": SOURCE,
        "named": "PAUSED automations",
        "order": ORDER,
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "paused_0700": PAUSED_0700,
        "paused_1300": PAUSED_1300,
        "friday_weekly_merged": FRIDAY_WEEKLY_MERGED,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "note": "PAUSED 07:00, 13:00 and Friday weekly 7716afb1 held; do not recreate; path held; no poll; no model; no UE; additive 20261215",
    }


if __name__ == "__main__":
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
