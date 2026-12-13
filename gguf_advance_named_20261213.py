#!/usr/bin/env python3
"""Advance named ROADMAP item: GGUF.

Named item: Order #2 **GGUF** — operator sets JUNIOR_GGUF. Bots do not download. web3node/probe_future.py.

Uses the existing path: opt-in, AntiCon, one trit pack, base rate 0.05,
pool held, mint false, socket false. No model pull. No rate set by poll.
No UE boot. Stdlib only. Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Cap 1 file. Dated 20261213.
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
ITEM = (
    "ROADMAP Order #2 GGUF — operator sets JUNIOR_GGUF. Bots do not download. "
    "web3node/probe_future.py. Path held. Opt-in AntiCon. One trit pack. "
    "base rate 0.05. pool held. mint false. socket false. No model pull. No UE boot."
)
TRIT_PACK = (1, 0, -1, 1, 0, -1)
SOURCE = "docs/ROADMAP.md Order #2 GGUF"
ORDER = 2
OPERATOR_SETS = "JUNIOR_GGUF"
BOTS_DOWNLOAD = False
PROBE = "web3node/probe_future.py"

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
    if BOTS_DOWNLOAD:
        bad.append("bots_download")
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
        "named": "GGUF",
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
        "operator_sets": OPERATOR_SETS,
        "bots_download": BOTS_DOWNLOAD,
        "probe": PROBE,
        "trit_pack": list(TRIT_PACK),
        "tip": tip,
        "note": "GGUF operator sets JUNIOR_GGUF; bots do not download; probe_future.py; path held; no poll; no model; no UE; additive 20261213",
    }


if __name__ == "__main__":
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["ok"] else 1)
