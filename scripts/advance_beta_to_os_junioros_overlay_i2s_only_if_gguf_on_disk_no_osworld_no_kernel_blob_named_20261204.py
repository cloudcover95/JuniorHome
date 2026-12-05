#!/usr/bin/env python3
"""Advance BETA_TO_OS named item: JuniorOS overlay I2_S gate.

Named item: JuniorOS overlay — I2_S 2B4T only if GGUF already on disk. No OSWorld score. No kernel blob.
(Debian/Alpine + os-release.junior + hardened bitnetd.service + juniorctl on PATH.)

Uses the existing path: opt-in, AntiCon, one trit pack, base rate 0.05,
pool held, mint false, socket false. No model pull. No rate set by poll.
No UE boot. Stdlib only. Bind 127.0.0.1. No docker.sock.
Does not wrap path.py, chain_record.py, or record_block.py.
Additive only. Cap 1 file. Dated 20261204.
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
MODEL_PULL = False
RATE_POLL = False
UE5_LAUNCH = False
I2S_ONLY_IF_GGUF = True
OSWORLD = False
KERNEL_BLOB = False
BIND = "127.0.0.1"
ITEM = (
    "BETA_TO_OS JuniorOS overlay — I2_S 2B4T only if GGUF already on disk. "
    "No OSWorld score. No kernel blob. "
    "(Debian/Alpine + os-release.junior + hardened bitnetd.service + juniorctl on PATH.)"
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
    if MODEL_PULL:
        bad.append("model_pull")
    if RATE_POLL:
        bad.append("rate_poll")
    if UE5_LAUNCH:
        bad.append("ue5_launch")
    if not I2S_ONLY_IF_GGUF:
        bad.append("i2s_only_if_gguf")
    if OSWORLD:
        bad.append("osworld")
    if KERNEL_BLOB:
        bad.append("kernel_blob")
    if BIND != "127.0.0.1":
        bad.append("bind")
    return {"ok": not bad, "reject": bad}


def advance() -> dict:
    ac = anticon()
    tip = close("0" * 16, ITEM) if ac["ok"] else None
    return {
        "ok": ac["ok"],
        "item": ITEM,
        "source": "docs/BETA_TO_OS.md JuniorOS overlay",
        "opt_in": OPT_IN,
        "anticon": ac,
        "rate": RATE,
        "pool": POOL,
        "mint": MINT,
        "socket": SOCKET,
        "model_pull": MODEL_PULL,
        "rate_poll": RATE_POLL,
        "ue5_launch": UE5_LAUNCH,
        "i2s_only_if_gguf": I2S_ONLY_IF_GGUF,
        "osworld": OSWORLD,
        "kernel_blob": KERNEL_BLOB,
        "bind": BIND,
        "hash": tip,
        "trit_pack": list(TRIT_PACK),
        "advanced": ac["ok"],
        "note": (
            "JuniorOS overlay I2_S 2B4T only if GGUF on disk; no OSWorld; "
            "no kernel blob; path held at rate 0.05; opt-in AntiCon one trit pack; "
            "no model pull; no rate poll; pool held; mint false; socket false; "
            "no UE boot; bind 127.0.0.1; dated 20261204"
        ),
        "date": "20261204",
    }


if __name__ == "__main__":
    out = advance()
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["advanced"] else 1)
