#!/usr/bin/env python3
"""Advance named ROADMAP item: Not this roadmap.

Named item: Not this roadmap — 0.0.0.0 SaaS, 4B pulls, MP/KAYA, second GitHub bot user.

Uses the existing path: opt-in, AntiCon, one trit pack, base rate 0.05,
pool held, mint false, socket false. No model pull. No rate set by poll.
No UE boot. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Cap 1 file. Dated 20261215. Those items held out.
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
SAAS_BIND = False
FOUR_B_PULL = False
MP_KAYA = False
SECOND_BOT = False
ITEM = (
    "ROADMAP Not this roadmap: 0.0.0.0 SaaS, 4B pulls, MP/KAYA, second GitHub bot user. "
    "Path held. Opt-in AntiCon. One trit pack. base rate 0.05. "
    "pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Not this roadmap"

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
    if SAAS_BIND:
        bad.append("saas_bind")
    if FOUR_B_PULL:
        bad.append("four_b_pull")
    if MP_KAYA:
        bad.append("mp_kaya")
    if SECOND_BOT:
        bad.append("second_bot")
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
        "named": "Not this roadmap",
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "ue5_launch": UE5_LAUNCH,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "saas_bind": SAAS_BIND,
        "four_b_pull": FOUR_B_PULL,
        "mp_kaya": MP_KAYA,
        "second_bot": SECOND_BOT,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "note": "Not this roadmap held out: no 0.0.0.0 SaaS, no 4B pulls, no MP/KAYA, no second GitHub bot; path held; no poll; no model; no UE; additive 20261215",
    }


if __name__ == "__main__":
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
